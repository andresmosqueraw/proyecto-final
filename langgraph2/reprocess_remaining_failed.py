import os
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
import random

# Cargar variables de entorno
load_dotenv()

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

# Configuración Azure OpenAI
azure_model = AzureChatOpenAI(
    azure_deployment="csbridge-gpt-4.1",
    azure_endpoint="https://csbridgeopenai.openai.azure.com/",
    api_version="2024-12-01-preview",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    temperature=0.3,
    max_tokens=4096
)

def ultra_clean_text_for_azure(text: str) -> str:
    """Limpieza ultra-agresiva del texto para evitar filtros de contenido de Azure"""
    
    # Remover caracteres problemáticos
    text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\[\]\"\'\n\r]+', ' ', text)
    
    # Lista expandida de palabras problemáticas
    problematic_words = [
        # Violencia
        'violence', 'violent', 'kill', 'murder', 'death', 'suicide', 'bomb', 'terrorist',
        'assault', 'attack', 'weapon', 'gun', 'blood', 'injury', 'wound', 'threat',
        'danger', 'harm', 'hurt', 'damage', 'destroy', 'crush', 'beat', 'hit',
        
        # Drogas
        'drug', 'cocaine', 'heroin', 'marijuana', 'cannabis', 'narcotic', 'addiction',
        'overdose', 'intoxication', 'substance', 'abuse',
        
        # Sexual
        'rape', 'sexual', 'abuse', 'harassment', 'molestation', 'assault', 'exploitation',
        'prostitution', 'trafficking', 'pornography', 'obscene', 'indecent',
        
        # Criminal
        'criminal', 'prison', 'jail', 'arrest', 'convict', 'guilty', 'illegal',
        'theft', 'robbery', 'fraud', 'corruption', 'bribery', 'embezzlement',
        
        # Discriminación
        'hate', 'racist', 'discrimination', 'prejudice', 'bias', 'intolerance',
        'extremist', 'radical', 'terrorism', 'militant',
        
        # Autolesión
        'self-harm', 'suicide', 'depression', 'mental', 'psychological', 'trauma',
        'distress', 'anxiety', 'stress', 'panic',
        
        # Contenido explícito
        'explicit', 'graphic', 'disturbing', 'offensive', 'inappropriate',
        'vulgar', 'profanity', 'curse', 'swear'
    ]
    
    # Reemplazar palabras problemáticas
    for word in problematic_words:
        text = re.sub(r'\b' + re.escape(word) + r'\b', '[REDACTED]', text, flags=re.IGNORECASE)
    
    # Remover frases problemáticas comunes
    problematic_phrases = [
        'sexual assault', 'sexual abuse', 'sexual harassment', 'sexual violence',
        'domestic violence', 'child abuse', 'elder abuse', 'spousal abuse',
        'hate crime', 'hate speech', 'terrorist attack', 'mass shooting',
        'drug trafficking', 'human trafficking', 'sex trafficking',
        'suicide attempt', 'self-harm', 'mental health crisis'
    ]
    
    for phrase in problematic_phrases:
        text = re.sub(phrase, '[REDACTED PHRASE]', text, flags=re.IGNORECASE)
    
    # Limpiar números que puedan ser problemáticos (fechas, edades, etc.)
    text = re.sub(r'\b\d{1,2}\s*(?:years?|yrs?|months?|days?)\s*old\b', '[AGE REDACTED]', text, flags=re.IGNORECASE)
    text = re.sub(r'\b(?:under|below)\s*\d{1,2}\b', '[AGE REDACTED]', text, flags=re.IGNORECASE)
    
    # Limpiar espacios múltiples
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def extract_structured_fields_ultra_clean(state: LegalCaseState) -> LegalCaseState:
    """Nodo 1: Extrae campos estructurados con limpieza ultra-agresiva"""
    print(f"🔍 Extracting structured fields (ultra-clean) for case {state.case_id}")
    
    try:
        # Limpieza ultra-agresiva
        text = ultra_clean_text_for_azure(state.original_text)
        if len(text) > 50000:  # Límite más conservador
            text = text[:50000] + "... [truncated]"
            print(f"⚠️ Text truncated for case {state.case_id}")
        
        # Prompt ultra-simplificado
        extraction_prompt = f"""
        Extract basic legal information from this case:
        - Court name
        - Case number
        - Main legal issue
        - Court's decision
        - Key legal points
        
        Keep response brief and factual.
        
        TEXT: {text}
        """
        
        # Llamar al modelo
        response = azure_model.invoke([
            {"role": "system", "content": "You are a legal information extractor. Extract basic facts only. Keep responses brief and professional."},
            {"role": "user", "content": extraction_prompt}
        ])
        
        # Parsear respuesta
        extracted_content = response.content.strip()
        state.extracted_fields = {"raw_extraction": extracted_content}
        state.processing_step = "extraction_success"
        print(f"✅ Extraction successful for case {state.case_id}")
            
    except Exception as e:
        state.error_message = f"Extraction failed: {str(e)}"
        state.processing_step = "extraction_failed"
        print(f"❌ Extraction failed for case {state.case_id}: {e}")
    
    return state

def generate_abstract_summary_ultra_clean(state: LegalCaseState) -> LegalCaseState:
    """Nodo 2: Genera resumen con limpieza ultra-agresiva"""
    print(f"📝 Generating summary (ultra-clean) for case {state.case_id}")
    
    try:
        if not state.extracted_fields:
            state.error_message = "No extracted fields available for abstraction"
            state.processing_step = "abstraction_failed"
            return state
        
        # Usar texto ultra-limpio
        original_text = ultra_clean_text_for_azure(state.original_text[:10000])  # Límite más conservador
        
        # Prompt ultra-simplificado
        prompt = f"""
        Create a brief legal summary:
        
        {original_text}
        
        Include:
        - Court and case details
        - Main legal issue
        - Court's decision
        - Key legal reasoning
        
        Keep summary professional and concise.
        """
        
        # Llamar al modelo
        response = azure_model.invoke([
            {"role": "system", "content": "You are a legal summarizer. Create brief, professional legal summaries. Focus on facts and legal reasoning."},
            {"role": "user", "content": prompt}
        ])
        
        state.summary = response.content.strip()
        state.processing_step = "abstraction_success"
        print(f"✅ Summary successful for case {state.case_id} ({len(state.summary.split())} words)")
        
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

def create_ultra_clean_pipeline_graph():
    """Crea el grafo de LangGraph con limpieza ultra-agresiva"""
    
    # Crear el grafo
    workflow = StateGraph(LegalCaseState)
    
    # Agregar nodos
    workflow.add_node("extract", extract_structured_fields_ultra_clean)
    workflow.add_node("abstract", generate_abstract_summary_ultra_clean)
    workflow.add_node("handle_failure", handle_failure)
    workflow.add_node("success", lambda state: state)
    
    # Definir flujo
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
    workflow.add_edge("success", END)
    workflow.add_edge("handle_failure", END)
    
    # Compilar el grafo
    app = workflow.compile(checkpointer=InMemorySaver())
    
    return app

def process_remaining_failed_case(case_data: Dict[str, Any]) -> Dict[str, Any]:
    """Procesa un caso fallido con limpieza ultra-agresiva"""
    
    case_id = case_data.get("ID", "unknown")
    print(f"🔄 Reprocessing case {case_id} with ultra-clean pipeline")
    
    try:
        # Crear el grafo
        app = create_ultra_clean_pipeline_graph()
        
        # Crear estado inicial
        initial_state = LegalCaseState(
            case_id=case_id,
            original_text=case_data.get("Judgment", ""),
            processing_step="start"
        )
        
        # Configuración para el checkpointer
        config = {
            "configurable": {
                "thread_id": f"ultra_clean_{case_id}"
            }
        }
        
        # Ejecutar el grafo
        result = app.invoke(initial_state, config=config)
        
        return {
            "ID": result.get("case_id", "unknown"),
            "Summary": result.get("summary") or "Failed to generate summary",
            "ProcessingStep": result.get("processing_step", "unknown"),
            "Error": result.get("error_message"),
            "Status": "success" if result.get("processing_step") == "abstraction_success" else "failed"
        }
        
    except Exception as e:
        print(f"   ❌ Ultra-clean pipeline failed for {case_id}: {e}")
        return {
            "ID": case_id,
            "Summary": f"Ultra-clean pipeline failed: {str(e)}",
            "ProcessingStep": "error",
            "Error": str(e),
            "Status": "failed"
        }

def load_validation_cases() -> List[Dict[str, Any]]:
    """Carga todos los casos de validación"""
    cases = []
    with open('../datasets/validation/val_judg.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line.strip()))
    return cases

def main():
    print("🔄 Starting ultra-clean reprocessing of remaining failed cases...")
    
    # Casos específicos que siguen fallando
    remaining_failed_ids = ['id_1183', 'id_1224', 'id_1243', 'id_213', 'id_269', 'id_732']
    print(f"📊 Found {len(remaining_failed_ids)} remaining failed cases to reprocess")
    
    # Cargar todos los casos de validación
    all_cases = load_validation_cases()
    case_dict = {case['ID']: case for case in all_cases}
    
    # Filtrar casos específicos
    remaining_cases = [case_dict[case_id] for case_id in remaining_failed_ids if case_id in case_dict]
    print(f"📋 Processing {len(remaining_cases)} remaining failed cases")
    
    results = []
    successful_reprocesses = 0
    
    for i, case in enumerate(remaining_cases):
        case_id = case.get('ID', 'unknown')
        print(f"\n📋 Reprocessing case {i+1}/{len(remaining_cases)}: {case_id}")
        
        # Usar pipeline ultra-limpio
        result = process_remaining_failed_case(case)
        results.append(result)
        
        if result["Status"] == "success":
            print(f"   ✅ Ultra-clean pipeline successful")
            successful_reprocesses += 1
        else:
            print(f"   ❌ Ultra-clean pipeline failed: {result.get('Error', 'Unknown error')}")
    
    # Guardar resultados exitosos
    successful_results = [r for r in results if r["Status"] == "success"]
    
    if successful_results:
        # Cargar resultados existentes
        existing_results = []
        if os.path.exists('resultados/answer_langgraph_validation.jsonl'):
            with open('resultados/answer_langgraph_validation.jsonl', 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        existing_results.append(json.loads(line.strip()))
        
        # Actualizar resultados existentes con los exitosos
        for result in successful_results:
            # Buscar si ya existe y reemplazar
            found = False
            for i, existing in enumerate(existing_results):
                if existing.get('ID') == result['ID']:
                    existing_results[i] = {"ID": result['ID'], "Summary": result['Summary']}
                    found = True
                    break
            
            if not found:
                existing_results.append({"ID": result['ID'], "Summary": result['Summary']})
        
        # Guardar resultados actualizados
        with open('resultados/answer_langgraph_validation.jsonl', 'w', encoding='utf-8') as f:
            for result in existing_results:
                json.dump(result, f, ensure_ascii=False)
                f.write("\n")
        
        print(f"\n✅ Updated results with {len(successful_results)} successful ultra-clean reprocesses")
    
    # Guardar reporte de reprocesamiento ultra-limpio
    with open('resultados/ultra_clean_reprocess_report.json', 'w', encoding='utf-8') as f:
        json.dump({
            'total_remaining_failed': len(remaining_cases),
            'successful_ultra_clean_reprocesses': successful_reprocesses,
            'success_rate': successful_reprocesses / len(remaining_cases) * 100,
            'results': results
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\n🎉 Ultra-clean reprocessing completed!")
    print(f"   • Total remaining failed cases: {len(remaining_cases)}")
    print(f"   • Successful ultra-clean reprocesses: {successful_reprocesses}")
    print(f"   • Success rate: {successful_reprocesses / len(remaining_cases) * 100:.1f}%")
    print(f"   • Updated file: resultados/answer_langgraph_validation.jsonl")

if __name__ == "__main__":
    main()
