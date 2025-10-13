import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
import numpy as np

# Cargar variables de entorno
load_dotenv()

# ============================================================================
# CONFIGURACIÓN Y MODELOS
# ============================================================================

# Configuración Azure OpenAI
azure_model = AzureChatOpenAI(
    azure_deployment="csbridge-gpt-4o-mini",
    azure_endpoint="https://csbridgeopenai.openai.azure.com/",
    api_version="2024-02-15-preview",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    temperature=0.3, # no se si quitar ya que no estaba en ipynb
    max_tokens=4096 # no se si quitar ya que no estaba en ipynb
)

# ============================================================================
# ESQUEMAS DE ESTADO
# ============================================================================

class LegalCaseState(BaseModel):
    """Estado del caso legal en el pipeline"""
    case_id: str = Field(description="ID del caso")
    original_text: str = Field(description="Texto original del juicio")
    extracted_fields: Optional[Dict[str, Any]] = Field(default=None, description="Campos extraídos")
    summary: Optional[str] = Field(default=None, description="Resumen generado")
    error_message: Optional[str] = Field(default=None, description="Mensaje de error si falla")
    processing_step: str = Field(default="start", description="Paso actual del procesamiento")
    retry_count: int = Field(default=0, description="Número de reintentos")
    max_retries: int = Field(default=2, description="Máximo de reintentos")

# ============================================================================
# PROMPTS OPTIMIZADOS
# ============================================================================

EXTRACTION_PROMPT = """You are an expert legal information extractor for Indian judgments.
Your task: extract structured information from the LEGAL JUDGMENT TEXT by copying literal segments and phrases.

CRITICAL INSTRUCTIONS FOR MAXIMUM ROUGE-L AND BLEU:
- COPY verbatim phrases and sentences from the original text
- DO NOT paraphrase or rephrase — extract exact textual segments
- Preserve original wording, terminology, and sentence structure
- Use literal quotes from the judgment for all fields
- Maintain exact punctuation, capitalization, and legal terminology

Required JSON schema (exact keys):
{{
  "ID": "<use provided id when available or empty>",
  "Court": "", 
  "Date": "", 
  "Parties": {{ "Petitioner": [], "Respondent": [] }},
  "Counsel": [],              # list of counsel names (verbatim from text)
  "ProceduralHistory": "",    # copy literal sentence(s) describing procedural background
  "Facts": [],                # array of verbatim sentences describing key facts
  "Issues": [],               # array of verbatim phrases/sentences stating legal questions
  "Arguments": [],            # array of verbatim sentences describing arguments
  "Decision": "",             # copy exact outcome statement from judgment
  "Reasoning": [],            # array of verbatim sentences explaining court's reasoning
  "Orders": "",               # copy exact operative orders/reliefs text
  "Citations": []             # list of exact case names / statutes as mentioned
}}

IMPORTANT:
- Output MUST be valid JSON only
- Extract by COPYING literal text segments — do not summarize or paraphrase
- If a field is not present, use empty string or []
- Preserve exact names, dates, legal terms from the original judgment

LEGAL JUDGMENT TEXT:
{text}"""

ABSTRACTION_PROMPT = """You are an expert legal summarizer optimized for MAXIMUM ROUGE-L and BLEU scores.

CRITICAL OPTIMIZATION STRATEGY:
- REUSE verbatim phrases and sentences from the extracted fields
- COPY literal n-grams (3-5+ word sequences) from the source text
- MINIMIZE paraphrasing — preserve original wording wherever possible
- MAINTAIN exact legal terminology, names, dates, and citations
- Build summary by CONCATENATING and ARRANGING literal text segments

Target specifications:
- Length: ~500 words (±25%)
- Maximize lexical overlap with reference summaries
- Preserve chronological flow and judicial objectivity
- NO section headers, titles, or bold formatting - write as continuous text

ASSEMBLY INSTRUCTIONS:
1. Start with verbatim party names and court/date information
2. Incorporate literal sentences from Facts, Issues, Arguments
3. Copy exact Decision and Reasoning statements
4. Include verbatim Orders and Citations
5. Link segments with minimal connecting phrases (use "and", "while", "following", etc.)
6. DO NOT create new phrasings — recombine existing text
7. DO NOT use any section headers, titles, or formatting - write as a natural flowing summary

Input: Use the extracted fields below and REUSE their literal text.

{extracted_fields}

Generate a comprehensive legal summary by REUSING and ARRANGING the literal text segments above. Write as a natural flowing narrative without any section headers or titles. Maximize word-for-word overlap while maintaining natural flow."""

# ============================================================================
# FUNCIONES DE PROCESAMIENTO (NODOS DEL GRAFO)
# ============================================================================

def extract_structured_fields(state: LegalCaseState) -> LegalCaseState:
    """Nodo 1: Extrae campos estructurados del texto legal"""
    print(f"🔍 Extracting structured fields for case {state.case_id}")
    
    try:
        # Truncar texto si es muy largo para evitar context length exceeded
        text = state.original_text
        if len(text) > 100000:  # Aproximadamente 25k tokens
            text = text[:100000] + "... [truncated]"
            print(f"⚠️ Text truncated for case {state.case_id}")
        
        # Crear prompt de extracción
        extraction_prompt = EXTRACTION_PROMPT.format(text=text)
        
        # Llamar al modelo
        response = azure_model.invoke([
            {"role": "system", "content": "You are a structured data extractor for legal judgments. Return only JSON or a JSON-like block."},
            {"role": "user", "content": extraction_prompt}
        ])
        
        # Parsear respuesta como JSON
        extracted_content = response.content.strip()
        
        # Intentar parsear como JSON
        try:
            extracted_fields = json.loads(extracted_content)
            state.extracted_fields = extracted_fields
            state.processing_step = "extraction_success"
            print(f"✅ Extraction successful for case {state.case_id}")
        except json.JSONDecodeError:
            # Si no es JSON válido, usar el texto tal como está
            state.extracted_fields = {"raw_extraction": extracted_content}
            state.processing_step = "extraction_partial"
            print(f"⚠️ Extraction returned non-JSON for case {state.case_id}")
            
    except Exception as e:
        state.error_message = f"Extraction failed: {str(e)}"
        state.processing_step = "extraction_failed"
        print(f"❌ Extraction failed for case {state.case_id}: {e}")
    
    return state

def generate_abstract_summary(state: LegalCaseState) -> LegalCaseState:
    """Nodo 2: Genera resumen abstractivo a partir de los campos extraídos"""
    print(f"📝 Generating abstract summary for case {state.case_id}")
    
    try:
        if not state.extracted_fields:
            state.error_message = "No extracted fields available for abstraction"
            state.processing_step = "abstraction_failed"
            return state
        
        # Convertir campos extraídos a string
        if isinstance(state.extracted_fields, dict):
            extracted_str = json.dumps(state.extracted_fields, ensure_ascii=False, indent=2)
        else:
            extracted_str = str(state.extracted_fields)
        
        # Crear prompt de abstracción
        abstraction_prompt = ABSTRACTION_PROMPT.format(extracted_fields=extracted_str)
        
        # Llamar al modelo
        response = azure_model.invoke([
            {"role": "system", "content": "You are an expert legal document summarizer, specialized in Indian Legal System."},
            {"role": "user", "content": abstraction_prompt}
        ])
        
        state.summary = response.content.strip()
        state.processing_step = "abstraction_success"
        print(f"✅ Abstraction successful for case {state.case_id} ({len(state.summary.split())} words)")
        
    except Exception as e:
        state.error_message = f"Abstraction failed: {str(e)}"
        state.processing_step = "abstraction_failed"
        print(f"❌ Abstraction failed for case {state.case_id}: {e}")
    
    return state

def handle_failure(state: LegalCaseState) -> LegalCaseState:
    """Nodo 3: Maneja fallos y aplica resumen genérico"""
    print(f"🔄 Handling failure for case {state.case_id}")
    
    # Resumen genérico de fallback
    GENERIC_SUMMARY = "This legal case involves judicial proceedings where the court examined the matter presented by the parties. The judgment addresses the legal arguments and evidence submitted during the hearing and provides a resolution based on applicable law."
    
    state.summary = GENERIC_SUMMARY
    state.processing_step = "fallback_applied"
    print(f"⚠️ Applied fallback summary for case {state.case_id}")
    
    return state

def should_retry(state: LegalCaseState) -> str:
    """Función de decisión: ¿debe reintentar o continuar?"""
    if state.retry_count < state.max_retries and state.processing_step in ["extraction_failed", "abstraction_failed"]:
        state.retry_count += 1
        print(f"🔄 Retrying case {state.case_id} (attempt {state.retry_count}/{state.max_retries})")
        return "retry"
    elif state.processing_step == "abstraction_success":
        return "success"
    else:
        return "failure"

# ============================================================================
# CONSTRUCCIÓN DEL GRAFO LANGGRAPH
# ============================================================================

def create_legal_pipeline_graph():
    """Crea el grafo de LangGraph para el pipeline legal con flujo explícito"""
    
    # Crear el grafo
    workflow = StateGraph(LegalCaseState)
    
    # Agregar nodos
    workflow.add_node("extract", extract_structured_fields)
    workflow.add_node("abstract", generate_abstract_summary)
    workflow.add_node("handle_failure", handle_failure)
    workflow.add_node("success", lambda state: state)  # Nodo de éxito explícito
    
    # Definir flujo explícito
    workflow.set_entry_point("extract")
    
    # Desde extract: ir a abstract si éxito, a handle_failure si falla
    workflow.add_conditional_edges(
        "extract",
        lambda state: "abstract" if state.processing_step in ["extraction_success", "extraction_partial"] else "handle_failure"
    )
    
    # Desde abstract: ir a success si éxito, a handle_failure si falla
    workflow.add_conditional_edges(
        "abstract",
        lambda state: "success" if state.processing_step == "abstraction_success" else "handle_failure"
    )
    
    # Conexiones explícitas
    workflow.add_edge("success", END)  # Éxito → Fin
    workflow.add_edge("handle_failure", END)  # Fallo → Fin
    
    # Compilar el grafo con checkpointing
    app = workflow.compile(checkpointer=InMemorySaver())
    
    return app

# ============================================================================
# EVALUACIÓN ROUGE/BLEU
# ============================================================================

def evaluate_summary(generated_summary: str, reference_summary: str) -> Dict[str, float]:
    """Evalúa un resumen generado contra uno de referencia usando ROUGE y BLEU"""
    try:
        from rouge_score import rouge_scorer
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        import numpy as np
        
        results = {}
        
        # ROUGE Scores
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        rouge_scores = scorer.score(reference_summary, generated_summary)
        
        results['rouge1_f'] = rouge_scores['rouge1'].fmeasure
        results['rouge2_f'] = rouge_scores['rouge2'].fmeasure
        results['rougeL_f'] = rouge_scores['rougeL'].fmeasure
        
        # BLEU Score
        try:
            reference_tokens = reference_summary.lower().split()
            generated_tokens = generated_summary.lower().split()
            smoothing = SmoothingFunction().method1
            bleu_score = sentence_bleu([reference_tokens], generated_tokens, smoothing_function=smoothing)
            results['bleu'] = bleu_score
        except Exception:
            results['bleu'] = 0.0
        
        return results
        
    except ImportError as e:
        print(f"⚠️ Evaluation libraries not available: {e}")
        return {'rouge1_f': 0.0, 'rouge2_f': 0.0, 'rougeL_f': 0.0, 'bleu': 0.0}

def evaluate_multiple_summaries(generated_summaries: List[str], reference_summaries: List[str]) -> Dict[str, float]:
    """Evalúa múltiples resúmenes y calcula estadísticas"""
    all_results = []
    
    for gen_sum, ref_sum in zip(generated_summaries, reference_summaries):
        result = evaluate_summary(gen_sum, ref_sum)
        all_results.append(result)
    
    # Calcular promedios
    avg_results = {}
    for metric in ['rouge1_f', 'rouge2_f', 'rougeL_f', 'bleu']:
        scores = [r[metric] for r in all_results if r[metric] is not None]
        avg_results[f'{metric}_mean'] = np.mean(scores) if scores else 0.0
        avg_results[f'{metric}_std'] = np.std(scores) if scores else 0.0
    
    return avg_results, all_results

# ============================================================================
# VISUALIZACIÓN DEL GRAFO
# ============================================================================

def visualize_graph(app):
    """Visualiza el grafo de LangGraph usando Mermaid con flujo explícito"""
    from IPython.display import Image, display

    print(app.get_graph().draw_mermaid())

# ============================================================================
# FUNCIONES DE UTILIDAD
# ============================================================================

def process_single_case(case_data: Dict[str, Any], app) -> Dict[str, Any]:
    """Procesa un caso individual usando el grafo de LangGraph"""
    
    # Crear estado inicial
    initial_state = LegalCaseState(
        case_id=case_data.get("ID", "unknown"),
        original_text=case_data.get("Judgment", ""),
        processing_step="start"
    )
    
    # Configuración para el checkpointer
    config = {
        "configurable": {
            "thread_id": f"case_{case_data.get('ID', 'unknown')}"
        }
    }
    
    # Ejecutar el grafo
    try:
        result = app.invoke(initial_state, config=config)
        
        # LangGraph devuelve un diccionario, no el objeto Pydantic
        return {
            "ID": result.get("case_id", "unknown"),
            "Summary": result.get("summary") or "Failed to generate summary",
            "ProcessingStep": result.get("processing_step", "unknown"),
            "Error": result.get("error_message"),
            "RetryCount": result.get("retry_count", 0)
        }
        
    except Exception as e:
        return {
            "ID": case_data.get("ID", "unknown"),
            "Summary": "Failed to generate summary",
            "ProcessingStep": "error",
            "Error": str(e),
            "RetryCount": 0
        }

def load_legal_data(judgments_path: str) -> List[Dict[str, Any]]:
    """Carga datos de juicios desde archivo JSONL"""
    judgments = []
    with open(judgments_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                judgments.append(json.loads(line.strip()))
    return judgments

def run_pipeline_on_dataset(dataset_path: str, output_path: str = "resultados/answer_langgraph.jsonl"):
    """Ejecuta el pipeline de LangGraph sobre un dataset completo"""
    
    print("🚀 Starting LangGraph Legal Pipeline")
    
    # Crear el grafo
    app = create_legal_pipeline_graph()
    print("✅ Graph created successfully")
    
    # Cargar datos
    cases = load_legal_data(dataset_path)
    print(f"📊 Loaded {len(cases)} cases")
    
    # Procesar casos
    results = []
    failed_cases = []
    
    for i, case in enumerate(cases):
        print(f"\n📋 Processing case {i+1}/{len(cases)}: {case.get('ID', 'unknown')}")
        
        result = process_single_case(case, app)
        results.append(result)
        
        if result["ProcessingStep"] in ["error", "fallback_applied"]:
            failed_cases.append(result["ID"])
        
        print(f"   Status: {result['ProcessingStep']}")
        if result["Error"]:
            print(f"   Error: {result['Error']}")
    
    # Guardar resultados
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for result in results:
            json.dump({"ID": result["ID"], "Summary": result["Summary"]}, f, ensure_ascii=False)
            f.write("\n")
    
    print(f"\n✅ Results saved to {output_path}")
    print(f"📊 Summary: {len(results)} total, {len(failed_cases)} failed")
    
    return results, failed_cases

# ============================================================================
# EJECUCIÓN PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    # Ejecutar pipeline sobre dataset de entrenamiento (solo 2 casos)
    train_path = '../datasets/train/train_judg.jsonl'
    train_ref_path = '../datasets/train/train_ref_summ.jsonl'
    output_path = 'resultados/answer_langgraph_unlimited_test.jsonl'
    
    # Cargar solo 2 casos para prueba
    print("🧪 Loading 2 test cases from training data...")
    all_cases = load_legal_data(train_path)
    test_cases = all_cases[:2]  # Solo los primeros 2
    
    # Cargar resúmenes de referencia para evaluación
    print("📚 Loading reference summaries for evaluation...")
    try:
        ref_summaries = load_legal_data(train_ref_path)
        ref_dict = {ref["ID"]: ref["Summary"] for ref in ref_summaries}
        print(f"✅ Loaded {len(ref_dict)} reference summaries")
    except Exception as e:
        print(f"⚠️ Could not load reference summaries: {e}")
        ref_dict = {}
    
    print(f"📊 Testing with {len(test_cases)} cases")
    
    # Crear el grafo
    app = create_legal_pipeline_graph()
    print("✅ Graph created successfully")
    
    # Visualizar el grafo
    visualize_graph(app)
    
    # Procesar casos de prueba
    results = []
    failed_cases = []
    evaluation_results = []
    
    for i, case in enumerate(test_cases):
        print(f"\n📋 Processing case {i+1}/{len(test_cases)}: {case.get('ID', 'unknown')}")
        
        result = process_single_case(case, app)
        results.append(result)
        
        if result["ProcessingStep"] in ["error", "fallback_applied"]:
            failed_cases.append(result["ID"])
        
        print(f"   Status: {result['ProcessingStep']}")
        if result["Error"]:
            print(f"   Error: {result['Error']}")
        
        # Evaluación ROUGE/BLEU si hay referencia
        case_id = case.get('ID', 'unknown')
        if case_id in ref_dict and result["ProcessingStep"] == "abstraction_success":
            print(f"   📊 Evaluating against reference...")
            eval_result = evaluate_summary(result["Summary"], ref_dict[case_id])
            evaluation_results.append({
                "ID": case_id,
                "rouge1_f": eval_result["rouge1_f"],
                "rouge2_f": eval_result["rouge2_f"],
                "rougeL_f": eval_result["rougeL_f"],
                "bleu": eval_result["bleu"]
            })
            print(f"   📈 ROUGE-L: {eval_result['rougeL_f']:.3f}, BLEU: {eval_result['bleu']:.3f}")
    
    # Calcular métricas promedio
    if evaluation_results:
        print(f"\n📊 EVALUATION RESULTS:")
        print(f"   • Cases evaluated: {len(evaluation_results)}")
        
        avg_rouge1 = np.mean([r["rouge1_f"] for r in evaluation_results])
        avg_rouge2 = np.mean([r["rouge2_f"] for r in evaluation_results])
        avg_rougeL = np.mean([r["rougeL_f"] for r in evaluation_results])
        avg_bleu = np.mean([r["bleu"] for r in evaluation_results])
        
        print(f"   • ROUGE-1: {avg_rouge1:.3f}")
        print(f"   • ROUGE-2: {avg_rouge2:.3f}")
        print(f"   • ROUGE-L: {avg_rougeL:.3f}")
        print(f"   • BLEU: {avg_bleu:.3f}")
        
        # Guardar resultados de evaluación
        eval_path = output_path.replace('.jsonl', '_evaluation.jsonl')
        with open(eval_path, "w", encoding="utf-8") as f:
            for eval_result in evaluation_results:
                json.dump(eval_result, f, ensure_ascii=False)
                f.write("\n")
        print(f"   • Evaluation results saved to: {eval_path}")
    
    # Guardar resultados
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for result in results:
            json.dump({"ID": result["ID"], "Summary": result["Summary"]}, f, ensure_ascii=False)
            f.write("\n")
    
    print(f"\n✅ Results saved to {output_path}")
    print(f"📊 Summary: {len(results)} total, {len(failed_cases)} failed")
    
    print("\n🎉 LangGraph Legal Pipeline (Unlimited) completed!")
    print(f"   • Output: {output_path}")
    print(f"   • Total cases: {len(results)}")
    print(f"   • Failed cases: {len(failed_cases)}")
    if failed_cases:
        print(f"   • Failed IDs: {failed_cases[:5]}{'...' if len(failed_cases) > 5 else ''}")
    
    # Mostrar comparación con pipeline original
    print(f"\n🔄 COMPARISON WITH ORIGINAL PIPELINE:")
    print(f"   • LangGraph Success Rate: {((len(results) - len(failed_cases)) / len(results) * 100):.1f}%")
    if evaluation_results:
        print(f"   • Average ROUGE-L: {avg_rougeL:.3f}")
        print(f"   • Average BLEU: {avg_bleu:.3f}")
    print(f"   • Features: Checkpointing, Error Handling, Graph Visualization, Unlimited Sentence Length")
