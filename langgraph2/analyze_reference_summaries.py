import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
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
    temperature=0.3,
    max_tokens=4096
)

# ============================================================================
# ESQUEMAS DE ESTADO
# ============================================================================

class SummaryAnalysisState(BaseModel):
    """Estado del análisis de resúmenes"""
    summary_id: str = Field(description="ID del resumen")
    original_summary: str = Field(description="Resumen original")
    sections: Optional[Dict[str, Any]] = Field(default=None, description="Secciones identificadas")
    patterns: Optional[Dict[str, Any]] = Field(default=None, description="Patrones encontrados")
    characteristics: Optional[Dict[str, Any]] = Field(default=None, description="Características del resumen")
    analysis_complete: bool = Field(default=False, description="Análisis completado")
    error_message: Optional[str] = Field(default=None, description="Mensaje de error si falla")

# ============================================================================
# PROMPTS DE ANÁLISIS
# ============================================================================

SECTION_ANALYSIS_PROMPT = """You are an expert legal document analyst. Analyze the following legal summary and identify its structural sections and components.

TASK: Identify and extract the main sections/parts of this legal summary.

Look for these common legal summary sections:
- Case Information (Court, Date, Parties)
- Procedural History
- Facts
- Legal Issues
- Arguments
- Decision/Outcome
- Reasoning
- Orders/Relief
- Citations

For each section found, provide:
1. Section name
2. Content excerpt (first 2-3 sentences)
3. Section type (factual, procedural, legal, etc.)

LEGAL SUMMARY TO ANALYZE:
{summary}

Return your analysis in JSON format:
{{
  "sections": [
    {{
      "name": "Section Name",
      "content": "Brief excerpt...",
      "type": "factual/procedural/legal/outcome",
      "start_position": "approximate position in text"
    }}
  ],
  "total_sections": number,
  "summary_structure": "description of overall structure"
}}"""

PATTERN_ANALYSIS_PROMPT = """You are an expert legal text pattern analyst. Analyze the following legal summary to identify linguistic and structural patterns.

TASK: Identify patterns in this legal summary including:

1. LINGUISTIC PATTERNS:
   - Legal terminology usage
   - Sentence structure patterns
   - Transition phrases
   - Citation patterns
   - Temporal markers

2. STRUCTURAL PATTERNS:
   - Information flow
   - Argument organization
   - Evidence presentation
   - Conclusion patterns

3. CONTENT PATTERNS:
   - Legal concepts mentioned
   - Procedural elements
   - Factual elements
   - Legal reasoning patterns

LEGAL SUMMARY TO ANALYZE:
{summary}

Return your analysis in JSON format:
{{
  "linguistic_patterns": {{
    "legal_terminology": ["term1", "term2", ...],
    "sentence_structures": "description",
    "transition_phrases": ["phrase1", "phrase2", ...],
    "citation_style": "description"
  }},
  "structural_patterns": {{
    "information_flow": "description",
    "argument_organization": "description",
    "evidence_presentation": "description"
  }},
  "content_patterns": {{
    "legal_concepts": ["concept1", "concept2", ...],
    "procedural_elements": ["element1", "element2", ...],
    "factual_elements": ["element1", "element2", ...]
  }}
}}"""

CHARACTERISTICS_ANALYSIS_PROMPT = """You are an expert legal document characteristics analyst. Analyze the following legal summary to identify its key characteristics and features.

TASK: Identify the characteristics of this legal summary including:

1. LENGTH & COMPLEXITY:
   - Word count
   - Sentence count
   - Average sentence length
   - Complexity level

2. LEGAL DOMAIN:
   - Area of law
   - Legal concepts
   - Court level
   - Jurisdiction

3. WRITING STYLE:
   - Formality level
   - Technical complexity
   - Clarity
   - Objectivity

4. CONTENT FOCUS:
   - Primary focus areas
   - Key legal issues
   - Important facts
   - Legal outcomes

LEGAL SUMMARY TO ANALYZE:
{summary}

Return your analysis in JSON format:
{{
  "length_complexity": {{
    "word_count": number,
    "sentence_count": number,
    "avg_sentence_length": number,
    "complexity_level": "low/medium/high"
  }},
  "legal_domain": {{
    "area_of_law": "description",
    "legal_concepts": ["concept1", "concept2", ...],
    "court_level": "description",
    "jurisdiction": "description"
  }},
  "writing_style": {{
    "formality_level": "low/medium/high",
    "technical_complexity": "low/medium/high",
    "clarity": "low/medium/high",
    "objectivity": "low/medium/high"
  }},
  "content_focus": {{
    "primary_focus": "description",
    "key_legal_issues": ["issue1", "issue2", ...],
    "important_facts": ["fact1", "fact2", ...],
    "legal_outcomes": ["outcome1", "outcome2", ...]
  }}
}}"""

# ============================================================================
# FUNCIONES DE ANÁLISIS (NODOS DEL GRAFO)
# ============================================================================

def analyze_sections(state: SummaryAnalysisState) -> SummaryAnalysisState:
    """Nodo 1: Analiza las secciones del resumen"""
    print(f"📋 Analyzing sections for summary {state.summary_id}")
    
    try:
        # Crear prompt de análisis de secciones
        section_prompt = SECTION_ANALYSIS_PROMPT.format(summary=state.original_summary)
        
        # Llamar al modelo
        response = azure_model.invoke([
            {"role": "system", "content": "You are an expert legal document analyst. Return only valid JSON."},
            {"role": "user", "content": section_prompt}
        ])
        
        # Parsear respuesta como JSON
        try:
            sections_data = json.loads(response.content.strip())
            state.sections = sections_data
            print(f"✅ Sections analysis completed for {state.summary_id}")
        except json.JSONDecodeError:
            state.sections = {"error": "Failed to parse sections analysis"}
            print(f"⚠️ Sections analysis returned non-JSON for {state.summary_id}")
            
    except Exception as e:
        state.error_message = f"Sections analysis failed: {str(e)}"
        print(f"❌ Sections analysis failed for {state.summary_id}: {e}")
    
    return state

def analyze_patterns(state: SummaryAnalysisState) -> SummaryAnalysisState:
    """Nodo 2: Analiza los patrones del resumen"""
    print(f"🔍 Analyzing patterns for summary {state.summary_id}")
    
    try:
        # Crear prompt de análisis de patrones
        patterns_prompt = PATTERN_ANALYSIS_PROMPT.format(summary=state.original_summary)
        
        # Llamar al modelo
        response = azure_model.invoke([
            {"role": "system", "content": "You are an expert legal text pattern analyst. Return only valid JSON."},
            {"role": "user", "content": patterns_prompt}
        ])
        
        # Parsear respuesta como JSON
        try:
            patterns_data = json.loads(response.content.strip())
            state.patterns = patterns_data
            print(f"✅ Patterns analysis completed for {state.summary_id}")
        except json.JSONDecodeError:
            state.patterns = {"error": "Failed to parse patterns analysis"}
            print(f"⚠️ Patterns analysis returned non-JSON for {state.summary_id}")
            
    except Exception as e:
        state.error_message = f"Patterns analysis failed: {str(e)}"
        print(f"❌ Patterns analysis failed for {state.summary_id}: {e}")
    
    return state

def analyze_characteristics(state: SummaryAnalysisState) -> SummaryAnalysisState:
    """Nodo 3: Analiza las características del resumen"""
    print(f"📊 Analyzing characteristics for summary {state.summary_id}")
    
    try:
        # Crear prompt de análisis de características
        characteristics_prompt = CHARACTERISTICS_ANALYSIS_PROMPT.format(summary=state.original_summary)
        
        # Llamar al modelo
        response = azure_model.invoke([
            {"role": "system", "content": "You are an expert legal document characteristics analyst. Return only valid JSON."},
            {"role": "user", "content": characteristics_prompt}
        ])
        
        # Parsear respuesta como JSON
        try:
            characteristics_data = json.loads(response.content.strip())
            state.characteristics = characteristics_data
            state.analysis_complete = True
            print(f"✅ Characteristics analysis completed for {state.summary_id}")
        except json.JSONDecodeError:
            state.characteristics = {"error": "Failed to parse characteristics analysis"}
            print(f"⚠️ Characteristics analysis returned non-JSON for {state.summary_id}")
            
    except Exception as e:
        state.error_message = f"Characteristics analysis failed: {str(e)}"
        print(f"❌ Characteristics analysis failed for {state.summary_id}: {e}")
    
    return state

# ============================================================================
# CONSTRUCCIÓN DEL GRAFO LANGGRAPH
# ============================================================================

def create_analysis_graph():
    """Crea el grafo de LangGraph para el análisis de resúmenes"""
    
    # Crear el grafo
    workflow = StateGraph(SummaryAnalysisState)
    
    # Agregar nodos
    workflow.add_node("analyze_sections", analyze_sections)
    workflow.add_node("analyze_patterns", analyze_patterns)
    workflow.add_node("analyze_characteristics", analyze_characteristics)
    
    # Definir flujo secuencial
    workflow.set_entry_point("analyze_sections")
    workflow.add_edge("analyze_sections", "analyze_patterns")
    workflow.add_edge("analyze_patterns", "analyze_characteristics")
    workflow.add_edge("analyze_characteristics", END)
    
    # Compilar el grafo
    app = workflow.compile(checkpointer=InMemorySaver())
    
    return app

# ============================================================================
# FUNCIONES DE UTILIDAD
# ============================================================================

def load_reference_summaries(summaries_path: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Carga resúmenes de referencia desde archivo JSONL"""
    summaries = []
    with open(summaries_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            if line.strip():
                summaries.append(json.loads(line.strip()))
    return summaries

def process_single_summary(summary_data: Dict[str, Any], app) -> Dict[str, Any]:
    """Procesa un resumen individual usando el grafo de LangGraph"""
    
    # Crear estado inicial
    initial_state = SummaryAnalysisState(
        summary_id=summary_data.get("ID", "unknown"),
        original_summary=summary_data.get("Summary", ""),
        analysis_complete=False
    )
    
    # Configuración para el checkpointer
    config = {
        "configurable": {
            "thread_id": f"analysis_{summary_data.get('ID', 'unknown')}"
        }
    }
    
    # Ejecutar el grafo
    try:
        result = app.invoke(initial_state, config=config)
        
        return {
            "ID": result.get("summary_id", "unknown"),
            "Sections": result.get("sections"),
            "Patterns": result.get("patterns"),
            "Characteristics": result.get("characteristics"),
            "AnalysisComplete": result.get("analysis_complete", False),
            "Error": result.get("error_message")
        }
        
    except Exception as e:
        return {
            "ID": summary_data.get("ID", "unknown"),
            "Sections": None,
            "Patterns": None,
            "Characteristics": None,
            "AnalysisComplete": False,
            "Error": str(e)
        }

def generate_summary_report(analysis_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Genera un reporte consolidado de todos los análisis"""
    
    report = {
        "total_summaries": len(analysis_results),
        "successful_analyses": len([r for r in analysis_results if r["AnalysisComplete"]]),
        "common_sections": {},
        "common_patterns": {},
        "common_characteristics": {},
        "summary_statistics": {}
    }
    
    # Analizar secciones comunes
    all_sections = []
    for result in analysis_results:
        if result["Sections"] and "sections" in result["Sections"]:
            for section in result["Sections"]["sections"]:
                all_sections.append(section.get("name", "Unknown"))
    
    if all_sections:
        from collections import Counter
        section_counts = Counter(all_sections)
        report["common_sections"] = dict(section_counts.most_common(10))
    
    # Analizar patrones comunes
    all_legal_terms = []
    for result in analysis_results:
        if result["Patterns"] and "linguistic_patterns" in result["Patterns"]:
            terms = result["Patterns"]["linguistic_patterns"].get("legal_terminology", [])
            all_legal_terms.extend(terms)
    
    if all_legal_terms:
        from collections import Counter
        term_counts = Counter(all_legal_terms)
        report["common_patterns"] = {"legal_terminology": dict(term_counts.most_common(15))}
    
    # Estadísticas de longitud
    word_counts = []
    for result in analysis_results:
        if result["Characteristics"] and "length_complexity" in result["Characteristics"]:
            word_count = result["Characteristics"]["length_complexity"].get("word_count", 0)
            if word_count > 0:
                word_counts.append(word_count)
    
    if word_counts:
        report["summary_statistics"] = {
            "avg_word_count": np.mean(word_counts),
            "min_word_count": min(word_counts),
            "max_word_count": max(word_counts),
            "std_word_count": np.std(word_counts)
        }
    
    return report

# ============================================================================
# EJECUCIÓN PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    # Configuración
    summaries_path = '../datasets/train/train_ref_summ.jsonl'
    output_path = 'resultados/reference_summaries_analysis_full.jsonl'
    report_path = 'resultados/analysis_report_full.json'
    
    print("🔍 Starting FULL Reference Summaries Analysis with LangGraph")
    
    # Cargar TODOS los resúmenes de referencia
    print("📚 Loading ALL reference summaries...")
    summaries = load_reference_summaries(summaries_path, limit=None)  # Sin límite
    print(f"✅ Loaded {len(summaries)} summaries")
    
    # Crear el grafo de análisis
    app = create_analysis_graph()
    print("✅ Analysis graph created successfully")
    
    # Procesar cada resumen con progreso
    analysis_results = []
    successful_count = 0
    failed_count = 0
    
    print(f"\n🚀 Starting analysis of {len(summaries)} summaries...")
    print("=" * 60)
    
    for i, summary in enumerate(summaries):
        print(f"\n📋 Analyzing summary {i+1}/{len(summaries)}: {summary.get('ID', 'unknown')}")
        
        try:
            result = process_single_summary(summary, app)
            analysis_results.append(result)
            
            if result['AnalysisComplete']:
                successful_count += 1
                print(f"   Status: ✅ Complete")
            else:
                failed_count += 1
                print(f"   Status: ❌ Failed")
                if result["Error"]:
                    print(f"   Error: {result['Error']}")
            
            # Mostrar progreso cada 50 resúmenes
            if (i + 1) % 50 == 0:
                print(f"\n📊 Progress: {i+1}/{len(summaries)} ({((i+1)/len(summaries)*100):.1f}%)")
                print(f"   ✅ Successful: {successful_count}")
                print(f"   ❌ Failed: {failed_count}")
                print("=" * 60)
                
        except Exception as e:
            failed_count += 1
            print(f"   Status: ❌ Exception: {str(e)}")
            analysis_results.append({
                "ID": summary.get('ID', 'unknown'),
                "Sections": None,
                "Patterns": None,
                "Characteristics": None,
                "AnalysisComplete": False,
                "Error": str(e)
            })
    
    print(f"\n📊 Final Progress: {len(summaries)}/{len(summaries)} (100.0%)")
    print(f"   ✅ Successful: {successful_count}")
    print(f"   ❌ Failed: {failed_count}")
    print("=" * 60)
    
    # Generar reporte consolidado
    print(f"\n📊 Generating consolidated report...")
    report = generate_summary_report(analysis_results)
    
    # Guardar resultados individuales
    os.makedirs("resultados", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for result in analysis_results:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(f"✅ Individual analyses saved to {output_path}")
    
    # Guardar reporte consolidado
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"✅ Consolidated report saved to {report_path}")
    
    # Mostrar resumen
    print(f"\n🎉 Analysis completed!")
    print(f"   • Total summaries analyzed: {report['total_summaries']}")
    print(f"   • Successful analyses: {report['successful_analyses']}")
    print(f"   • Success rate: {(report['successful_analyses'] / report['total_summaries'] * 100):.1f}%")
    
    if report["summary_statistics"]:
        stats = report["summary_statistics"]
        print(f"   • Average word count: {stats['avg_word_count']:.0f}")
        print(f"   • Word count range: {stats['min_word_count']:.0f} - {stats['max_word_count']:.0f}")
    
    if report["common_sections"]:
        print(f"   • Most common sections: {list(report['common_sections'].keys())[:5]}")
    
    if report["common_patterns"]:
        print(f"   • Legal terminology found: {len(report['common_patterns'].get('legal_terminology', {}))} terms")
