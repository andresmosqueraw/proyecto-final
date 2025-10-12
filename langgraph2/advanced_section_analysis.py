import json
import os
from collections import defaultdict, Counter
from typing import Dict, List, Any
import numpy as np
import re
from datetime import datetime

def load_multiline_json(data_path: str) -> List[Dict[str, Any]]:
    """Carga datos del archivo JSON multilínea"""
    data = []
    
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Buscar el patrón de objetos JSON separados
        json_objects = []
        current_object = ""
        brace_count = 0
        in_string = False
        escape_next = False
        
        for char in content:
            if escape_next:
                current_object += char
                escape_next = False
                continue
                
            if char == '\\':
                escape_next = True
                current_object += char
                continue
                
            if char == '"' and not escape_next:
                in_string = not in_string
                current_object += char
                continue
                
            if not in_string:
                if char == '{':
                    brace_count += 1
                    current_object += char
                elif char == '}':
                    brace_count -= 1
                    current_object += char
                    if brace_count == 0:
                        json_objects.append(current_object.strip())
                        current_object = ""
                else:
                    current_object += char
            else:
                current_object += char
        
        # Parsear cada objeto JSON
        for obj_str in json_objects:
            if obj_str.strip():
                try:
                    obj = json.loads(obj_str)
                    data.append(obj)
                except json.JSONDecodeError as e:
                    continue
                    
    except Exception as e:
        print(f"Error loading file: {e}")
        
    return data

def analyze_linguistic_features(text: str) -> Dict[str, Any]:
    """Analiza características lingüísticas avanzadas de un texto"""
    if not text or not isinstance(text, str):
        return {}
    
    # Características básicas
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # Análisis de complejidad
    avg_word_length = np.mean([len(word) for word in words]) if words else 0
    avg_sentence_length = len(words) / len(sentences) if sentences else 0
    
    # Análisis de vocabulario
    unique_words = len(set(word.lower() for word in words))
    vocabulary_richness = unique_words / len(words) if words else 0
    
    # Análisis de puntuación
    punctuation_count = len(re.findall(r'[.!?,;:]', text))
    punctuation_density = punctuation_count / len(words) if words else 0
    
    # Análisis de mayúsculas (nombres propios, acrónimos)
    capitalized_words = len(re.findall(r'\b[A-Z][a-z]+\b', text))
    all_caps_words = len(re.findall(r'\b[A-Z]{2,}\b', text))
    
    # Análisis de números
    numbers = len(re.findall(r'\b\d+\b', text))
    number_density = numbers / len(words) if words else 0
    
    # Análisis de conectores legales
    legal_connectors = [
        'however', 'therefore', 'furthermore', 'moreover', 'consequently',
        'nevertheless', 'notwithstanding', 'whereas', 'inasmuch as',
        'pursuant to', 'in accordance with', 'subject to', 'provided that'
    ]
    connector_count = sum(text.lower().count(connector) for connector in legal_connectors)
    
    # Análisis de citas y referencias
    citation_patterns = len(re.findall(r'\[.*?\]', text))  # [Case Name]
    quote_patterns = len(re.findall(r'"[^"]*"', text))  # "Quoted text"
    
    # Análisis de términos legales específicos
    legal_terms = [
        'court', 'judge', 'plaintiff', 'defendant', 'petitioner', 'respondent',
        'appeal', 'judgment', 'order', 'ruling', 'decision', 'verdict',
        'evidence', 'testimony', 'witness', 'prosecution', 'defense',
        'jurisdiction', 'venue', 'standing', 'moot', 'ripe'
    ]
    legal_term_count = sum(text.lower().count(term) for term in legal_terms)
    legal_term_density = legal_term_count / len(words) if words else 0
    
    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "avg_word_length": round(avg_word_length, 2),
        "avg_sentence_length": round(avg_sentence_length, 2),
        "vocabulary_richness": round(vocabulary_richness, 3),
        "punctuation_density": round(punctuation_density, 3),
        "capitalized_words": capitalized_words,
        "all_caps_words": all_caps_words,
        "number_density": round(number_density, 3),
        "legal_connector_count": connector_count,
        "citation_count": citation_patterns,
        "quote_count": quote_patterns,
        "legal_term_density": round(legal_term_density, 3)
    }

def analyze_structural_patterns(text: str) -> Dict[str, Any]:
    """Analiza patrones estructurales del texto"""
    if not text or not isinstance(text, str):
        return {}
    
    # Análisis de párrafos
    paragraphs = text.split('\n\n')
    paragraph_count = len([p for p in paragraphs if p.strip()])
    
    # Análisis de listas y enumeraciones
    bullet_points = len(re.findall(r'^\s*[•\-\*]\s', text, re.MULTILINE))
    numbered_lists = len(re.findall(r'^\s*\d+\.\s', text, re.MULTILINE))
    
    # Análisis de conectores estructurales
    structural_connectors = [
        'first', 'second', 'third', 'finally', 'lastly',
        'initially', 'subsequently', 'consequently', 'accordingly',
        'in addition', 'furthermore', 'moreover', 'however'
    ]
    structural_connector_count = sum(text.lower().count(connector) for connector in structural_connectors)
    
    # Análisis de preguntas retóricas
    rhetorical_questions = len(re.findall(r'\?', text))
    
    # Análisis de énfasis (palabras en mayúsculas, cursiva simulada)
    emphasis_patterns = len(re.findall(r'\b[A-Z]{3,}\b', text))
    
    return {
        "paragraph_count": paragraph_count,
        "bullet_points": bullet_points,
        "numbered_lists": numbered_lists,
        "structural_connector_count": structural_connector_count,
        "rhetorical_questions": rhetorical_questions,
        "emphasis_patterns": emphasis_patterns
    }

def analyze_content_themes(text: str) -> Dict[str, Any]:
    """Analiza temas y contenido específico del texto"""
    if not text or not isinstance(text, str):
        return {}
    
    # Temas legales específicos
    legal_themes = {
        'constitutional': ['constitution', 'constitutional', 'fundamental rights', 'due process'],
        'criminal': ['criminal', 'offense', 'penalty', 'punishment', 'guilt', 'innocence'],
        'civil': ['civil', 'liability', 'damages', 'compensation', 'tort'],
        'administrative': ['administrative', 'regulatory', 'compliance', 'authority'],
        'family': ['family', 'marriage', 'divorce', 'custody', 'support'],
        'property': ['property', 'ownership', 'title', 'possession', 'real estate'],
        'contract': ['contract', 'agreement', 'breach', 'performance', 'consideration'],
        'tort': ['tort', 'negligence', 'liability', 'damages', 'injury']
    }
    
    theme_counts = {}
    for theme, keywords in legal_themes.items():
        count = sum(text.lower().count(keyword) for keyword in keywords)
        theme_counts[theme] = count
    
    # Análisis de entidades legales
    court_mentions = len(re.findall(r'\b(?:court|tribunal|bench)\b', text, re.IGNORECASE))
    case_mentions = len(re.findall(r'\b(?:case|matter|proceeding|litigation)\b', text, re.IGNORECASE))
    party_mentions = len(re.findall(r'\b(?:plaintiff|defendant|petitioner|respondent|appellant|appellee)\b', text, re.IGNORECASE))
    
    # Análisis de procedimientos legales
    procedural_terms = [
        'filing', 'motion', 'hearing', 'trial', 'appeal', 'review',
        'submission', 'argument', 'evidence', 'testimony', 'witness'
    ]
    procedural_count = sum(text.lower().count(term) for term in procedural_terms)
    
    return {
        "legal_themes": theme_counts,
        "court_mentions": court_mentions,
        "case_mentions": case_mentions,
        "party_mentions": party_mentions,
        "procedural_terms": procedural_count
    }

def analyze_advanced_section_characteristics(data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analiza características avanzadas de secciones por área de derecho"""
    print("🔍 Analyzing advanced section characteristics...")
    
    # Estructura para almacenar datos por dominio
    domain_analysis = defaultdict(lambda: defaultdict(list))
    
    successful_count = 0
    
    for item in data:
        if isinstance(item, dict):
            # Extraer área de derecho
            area_of_law = None
            if item.get("Characteristics") and "legal_domain" in item["Characteristics"]:
                legal_domain = item["Characteristics"]["legal_domain"]
                area_of_law = legal_domain.get("area_of_law", "")
            
            if not area_of_law or not area_of_law.strip():
                continue
            
            # Extraer secciones
            if item.get("Sections") and "sections" in item["Sections"]:
                sections = item["Sections"]["sections"]
                if isinstance(sections, list):
                    for section in sections:
                        if isinstance(section, dict) and "name" in section and "content" in section:
                            section_name = section["name"]
                            section_content = section.get("content", "")
                            
                            if section_content:
                                # Analizar características lingüísticas
                                linguistic_features = analyze_linguistic_features(section_content)
                                
                                # Analizar patrones estructurales
                                structural_patterns = analyze_structural_patterns(section_content)
                                
                                # Analizar temas de contenido
                                content_themes = analyze_content_themes(section_content)
                                
                                # Almacenar análisis
                                domain_analysis[area_of_law][section_name].append({
                                    "linguistic": linguistic_features,
                                    "structural": structural_patterns,
                                    "content": content_themes
                                })
                    
                    successful_count += 1
    
    print(f"✅ Processed {successful_count} summaries with advanced analysis")
    
    # Procesar y agregar estadísticas
    result = {}
    
    for domain, sections in domain_analysis.items():
        domain_stats = {}
        
        for section_name, analyses in sections.items():
            if not analyses:
                continue
            
            # Agregar estadísticas lingüísticas
            linguistic_stats = defaultdict(list)
            for analysis in analyses:
                for key, value in analysis["linguistic"].items():
                    if isinstance(value, (int, float)):
                        linguistic_stats[key].append(value)
            
            # Agregar estadísticas estructurales
            structural_stats = defaultdict(list)
            for analysis in analyses:
                for key, value in analysis["structural"].items():
                    if isinstance(value, (int, float)):
                        structural_stats[key].append(value)
            
            # Agregar estadísticas de contenido
            content_stats = defaultdict(list)
            for analysis in analyses:
                for key, value in analysis["content"].items():
                    if isinstance(value, (int, float)):
                        content_stats[key].append(value)
            
            # Calcular promedios y estadísticas
            section_stats = {
                "sample_count": len(analyses),
                "linguistic_characteristics": {
                    key: {
                        "avg": float(round(np.mean(values), 2)),
                        "std": float(round(np.std(values), 2)),
                        "min": float(round(np.min(values), 2)),
                        "max": float(round(np.max(values), 2))
                    } for key, values in linguistic_stats.items() if values
                },
                "structural_patterns": {
                    key: {
                        "avg": float(round(np.mean(values), 2)),
                        "std": float(round(np.std(values), 2)),
                        "min": float(round(np.min(values), 2)),
                        "max": float(round(np.max(values), 2))
                    } for key, values in structural_stats.items() if values
                },
                "content_themes": {
                    key: {
                        "avg": float(round(np.mean(values), 2)),
                        "std": float(round(np.std(values), 2)),
                        "min": float(round(np.min(values), 2)),
                        "max": float(round(np.max(values), 2))
                    } for key, values in content_stats.items() if values
                }
            }
            
            domain_stats[section_name] = section_stats
        
        result[domain] = domain_stats
    
    return result

def main():
    """Función principal"""
    print("🔍 Advanced Section Characteristics Analysis")
    
    # Configuración
    data_path = 'resultados/reference_summaries_analysis_full.jsonl'
    output_path = 'resultados/advanced_section_characteristics.json'
    
    # Cargar datos
    print("📚 Loading JSONL data...")
    data = load_multiline_json(data_path)
    print(f"✅ Loaded {len(data)} records")
    
    if not data:
        print("❌ No data loaded. Exiting.")
        return
    
    # Analizar características avanzadas
    print("\n🚀 Analyzing advanced section characteristics...")
    print("=" * 60)
    
    advanced_analysis = analyze_advanced_section_characteristics(data)
    
    # Guardar resultados
    os.makedirs("resultados", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(advanced_analysis, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Advanced analysis saved to {output_path}")
    
    # Mostrar resultados para los dominios principales
    print(f"\n🎉 Advanced Section Characteristics Analysis completed!")
    
    # Mostrar análisis para los primeros 3 dominios
    for i, (domain, sections) in enumerate(list(advanced_analysis.items())[:3]):
        print(f"\n📊 {domain}:")
        for section_name, stats in list(sections.items())[:3]:  # Primeras 3 secciones
            print(f"   • {section_name} ({stats['sample_count']} samples):")
            
            # Mostrar características lingüísticas más importantes
            linguistic = stats.get('linguistic_characteristics', {})
            if 'vocabulary_richness' in linguistic:
                print(f"     - Vocabulary richness: {linguistic['vocabulary_richness']['avg']:.3f}")
            if 'legal_term_density' in linguistic:
                print(f"     - Legal term density: {linguistic['legal_term_density']['avg']:.3f}")
            if 'avg_sentence_length' in linguistic:
                print(f"     - Avg sentence length: {linguistic['avg_sentence_length']['avg']:.1f}")
            
            # Mostrar patrones estructurales
            structural = stats.get('structural_patterns', {})
            if 'structural_connector_count' in structural:
                print(f"     - Structural connectors: {structural['structural_connector_count']['avg']:.1f}")
            
            # Mostrar temas de contenido
            content = stats.get('content_themes', {})
            if 'legal_themes' in content:
                print(f"     - Legal themes: {content['legal_themes']['avg']:.1f}")

if __name__ == "__main__":
    main()
