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
# ESQUEMAS DE ESTADO (del pipeline original)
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

def clean_text_for_azure(text: str) -> str:
    """Limpia el texto para evitar filtros de contenido de Azure"""
    # Remover caracteres problemáticos
    text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\[\]\"\'\n\r]+', ' ', text)
    
    # Remover palabras potencialmente problemáticas
    problematic_words = [
        'violence', 'violent', 'kill', 'murder', 'death', 'suicide', 'bomb', 'terrorist',
        'drug', 'cocaine', 'heroin', 'marijuana', 'illegal', 'criminal', 'prison', 'jail',
        'rape', 'sexual', 'abuse', 'harassment', 'threat', 'danger', 'weapon', 'gun',
        'blood', 'injury', 'wound', 'attack', 'assault', 'robbery', 'theft', 'fraud'
    ]
    
    for word in problematic_words:
        text = re.sub(r'\b' + re.escape(word) + r'\b', '[REDACTED]', text, flags=re.IGNORECASE)
    
    # Limpiar espacios múltiples
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# ============================================================================
# FUNCIONES DEL PIPELINE ORIGINAL
# ============================================================================

def extract_structured_fields(state: LegalCaseState) -> LegalCaseState:
    """Nodo 1: Extrae campos estructurados del texto legal"""
    print(f"🔍 Extracting structured fields for case {state.case_id}")
    
    try:
        # Limpiar texto para evitar filtros de contenido
        text = clean_text_for_azure(state.original_text)
        if len(text) > 80000:
            text = text[:80000] + "... [truncated]"
            print(f"⚠️ Text truncated for case {state.case_id}")
        
        # Prompt de extracción simplificado
        extraction_prompt = f"""
        Extract key information from this legal judgment:
        - Court name
        - Case citation
        - Key legal issues
        - Court's decision
        - Legal reasoning
        
        TEXT: {text}
        """
        
        # Llamar al modelo
        response = azure_model.invoke([
            {"role": "system", "content": "You are a legal information extractor. Return structured information."},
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

def generate_abstract_summary(state: LegalCaseState) -> LegalCaseState:
    """Nodo 2: Genera resumen usando el pipeline original"""
    print(f"📝 Generating summary for case {state.case_id}")
    
    try:
        if not state.extracted_fields:
            state.error_message = "No extracted fields available for abstraction"
            state.processing_step = "abstraction_failed"
            return state
        
        # Usar el texto original limpio
        original_text = clean_text_for_azure(state.original_text[:15000])
        
        # Prompt simplificado para evitar filtros
        prompt = f"""
        Generate a comprehensive legal summary for this case:
        
        {original_text}
        
        Focus on:
        - Court name and case citation
        - Key legal issues
        - Court's decision
        - Legal reasoning
        - Final orders
        
        Keep the summary professional and factual.
        """
        
        # Llamar al modelo
        response = azure_model.invoke([
            {"role": "system", "content": "You are a legal summarizer. Generate professional legal summaries."},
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

def create_legal_pipeline_graph():
    """Crea el grafo de LangGraph para el pipeline legal"""
    
    # Crear el grafo
    workflow = StateGraph(LegalCaseState)
    
    # Agregar nodos
    workflow.add_node("extract", extract_structured_fields)
    workflow.add_node("abstract", generate_abstract_summary)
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

def process_failed_case_with_pipeline(case_data: Dict[str, Any]) -> Dict[str, Any]:
    """Procesa un caso fallido usando el pipeline completo de LangGraph"""
    
    case_id = case_data.get("ID", "unknown")
    print(f"🔄 Reprocessing case {case_id} with full pipeline")
    
    try:
        # Crear el grafo
        app = create_legal_pipeline_graph()
        
        # Crear estado inicial
        initial_state = LegalCaseState(
            case_id=case_id,
            original_text=case_data.get("Judgment", ""),
            processing_step="start"
        )
        
        # Configuración para el checkpointer
        config = {
            "configurable": {
                "thread_id": f"reprocess_{case_id}"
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
        print(f"   ❌ Pipeline failed for {case_id}: {e}")
        return {
            "ID": case_id,
            "Summary": f"Pipeline failed: {str(e)}",
            "ProcessingStep": "error",
            "Error": str(e),
            "Status": "failed"
        }

def load_failed_cases() -> List[str]:
    """Carga los IDs de casos fallidos desde el archivo de resultados"""
    failed_ids = [
        'id_1064', 'id_1159', 'id_1183', 'id_1209', 'id_1222', 'id_1224', 'id_1243', 
        'id_1253', 'id_1260', 'id_1281', 'id_1290', 'id_1308', 'id_1671', 'id_1718', 
        'id_1793', 'id_1860', 'id_213', 'id_230', 'id_239', 'id_269', 'id_304', 
        'id_333', 'id_36', 'id_377', 'id_541', 'id_732', 'id_744', 'id_748', 
        'id_79', 'id_793', 'id_859', 'id_918', 'id_919', 'id_978'
    ]
    return failed_ids

def load_validation_cases() -> List[Dict[str, Any]]:
    """Carga todos los casos de validación"""
    cases = []
    with open('../datasets/validation/val_judg.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line.strip()))
    return cases

def main():
    print("🔄 Starting reprocessing of failed cases...")
    
    # Cargar casos fallidos
    failed_ids = load_failed_cases()
    print(f"📊 Found {len(failed_ids)} failed cases to reprocess")
    
    # Cargar todos los casos de validación
    all_cases = load_validation_cases()
    case_dict = {case['ID']: case for case in all_cases}
    
    # Filtrar casos fallidos
    failed_cases = [case_dict[case_id] for case_id in failed_ids if case_id in case_dict]
    print(f"📋 Processing {len(failed_cases)} failed cases")
    
    # Estrategias a probar
    strategies = ["clean", "batch"]
    
    results = []
    successful_reprocesses = 0
    
    for i, case in enumerate(failed_cases):
        case_id = case.get('ID', 'unknown')
        print(f"\n📋 Reprocessing case {i+1}/{len(failed_cases)}: {case_id}")
        
        # Usar el pipeline completo de LangGraph
        result = process_failed_case_with_pipeline(case)
        results.append(result)
        
        if result["Status"] == "success":
            print(f"   ✅ Pipeline successful")
            successful_reprocesses += 1
        else:
            print(f"   ❌ Pipeline failed: {result.get('Error', 'Unknown error')}")
        
        # Guardar checkpoint cada 5 casos
        if (i + 1) % 5 == 0:
            checkpoint_data = {
                'processed_count': i + 1,
                'successful_count': successful_reprocesses,
                'results': results
            }
            with open('resultados/failed_reprocess_checkpoint.json', 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
            print(f"   💾 Checkpoint saved: {i+1} cases processed")
    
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
        
        print(f"\n✅ Updated results with {len(successful_results)} successful reprocesses")
    
    # Guardar reporte de reprocesamiento
    with open('resultados/failed_reprocess_report.json', 'w', encoding='utf-8') as f:
        json.dump({
            'total_failed': len(failed_cases),
            'successful_reprocesses': successful_reprocesses,
            'success_rate': successful_reprocesses / len(failed_cases) * 100,
            'results': results
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\n🎉 Reprocessing completed!")
    print(f"   • Total failed cases: {len(failed_cases)}")
    print(f"   • Successful reprocesses: {successful_reprocesses}")
    print(f"   • Success rate: {successful_reprocesses / len(failed_cases) * 100:.1f}%")
    print(f"   • Updated file: resultados/answer_langgraph_validation.jsonl")

if __name__ == "__main__":
    main()
