import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Any, Tuple
import numpy as np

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

def analyze_all_summaries(data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analiza TODOS los resúmenes para generar taxonomía completa"""
    print("📋 Analyzing ALL summaries for comprehensive taxonomy...")
    
    all_section_orders = []
    all_section_contents = defaultdict(list)
    all_section_types = defaultdict(list)
    all_section_positions = defaultdict(list)
    all_legal_terms = []
    all_characteristics = []
    
    successful_count = 0
    
    for item in data:
        if isinstance(item, dict) and item.get("Sections") and "sections" in item["Sections"]:
            sections = item["Sections"]["sections"]
            if isinstance(sections, list) and sections:
                # Extraer orden de secciones
                section_names = []
                for s in sections:
                    if isinstance(s, dict) and "name" in s:
                        section_names.append(s["name"])
                
                if section_names:
                    all_section_orders.append(section_names)
                    
                    # Extraer contenido y tipos de cada sección
                    for section in sections:
                        if isinstance(section, dict):
                            section_name = section.get("name", "Unknown")
                            content = section.get("content", "")
                            section_type = section.get("type", "unknown")
                            position = section.get("start_position", "0")
                            
                            if content:
                                all_section_contents[section_name].append(content)
                            all_section_types[section_name].append(section_type)
                            all_section_positions[section_name].append(position)
                    
                    successful_count += 1
        
        # Extraer patrones y características de TODOS los resúmenes
        if isinstance(item, dict):
            # Patrones lingüísticos
            if item.get("Patterns") and "linguistic_patterns" in item["Patterns"]:
                linguistic = item["Patterns"]["linguistic_patterns"]
                if "legal_terminology" in linguistic:
                    all_legal_terms.extend(linguistic["legal_terminology"])
            
            # Características
            if item.get("Characteristics"):
                all_characteristics.append(item["Characteristics"])
    
    print(f"✅ Processed {successful_count} summaries with sections")
    print(f"✅ Collected {len(all_legal_terms)} legal terms")
    print(f"✅ Collected {len(all_characteristics)} characteristic records")
    
    # Analizar TODOS los patrones de orden
    order_patterns = Counter()
    for order in all_section_orders:
        if order:
            order_tuple = tuple(order)
            order_patterns[order_tuple] += 1
    
    # Encontrar el orden más común
    most_common_order = order_patterns.most_common(1)[0][0] if order_patterns else []
    most_common_frequency = order_patterns.most_common(1)[0][1] if order_patterns else 0
    
    # Calcular estadísticas de orden
    total_orders = len(all_section_orders)
    order_confidence = (most_common_frequency / total_orders) * 100 if total_orders > 0 else 0
    
    # Analizar posiciones promedio de cada sección
    section_avg_positions = {}
    for section_name, positions in all_section_positions.items():
        if positions:
            numeric_positions = []
            for pos in positions:
                try:
                    numeric_positions.append(int(pos))
                except ValueError:
                    continue
            
            if numeric_positions:
                section_avg_positions[section_name] = {
                    "avg_position": sum(numeric_positions) / len(numeric_positions),
                    "min_position": min(numeric_positions),
                    "max_position": max(numeric_positions),
                    "count": len(numeric_positions),
                    "frequency_percentage": (len(numeric_positions) / successful_count) * 100
                }
    
    # Ordenar secciones por posición promedio
    sorted_sections = sorted(
        section_avg_positions.items(), 
        key=lambda x: x[1]["avg_position"]
    )
    
    # Analizar terminología legal de TODOS los resúmenes
    legal_term_counts = Counter(all_legal_terms)
    
    # Analizar características de TODOS los resúmenes
    word_counts = []
    sentence_counts = []
    complexity_levels = []
    legal_domains = []
    
    for char_data in all_characteristics:
        if "length_complexity" in char_data:
            length_data = char_data["length_complexity"]
            word_count = length_data.get("word_count", 0)
            sentence_count = length_data.get("sentence_count", 0)
            complexity = length_data.get("complexity_level", "")
            
            if word_count > 0:
                word_counts.append(word_count)
            if sentence_count > 0:
                sentence_counts.append(sentence_count)
            if complexity:
                complexity_levels.append(complexity)
        
        if "legal_domain" in char_data:
            domain_data = char_data["legal_domain"]
            area_of_law = domain_data.get("area_of_law", "")
            if area_of_law:
                legal_domains.append(area_of_law)
    
    # Estadísticas de características
    characteristics_stats = {
        "word_count_stats": {
            "avg": np.mean(word_counts) if word_counts else 0,
            "min": min(word_counts) if word_counts else 0,
            "max": max(word_counts) if word_counts else 0,
            "std": np.std(word_counts) if word_counts else 0,
            "count": len(word_counts)
        },
        "sentence_count_stats": {
            "avg": np.mean(sentence_counts) if sentence_counts else 0,
            "min": min(sentence_counts) if sentence_counts else 0,
            "max": max(sentence_counts) if sentence_counts else 0,
            "std": np.std(sentence_counts) if sentence_counts else 0,
            "count": len(sentence_counts)
        },
        "complexity_distribution": dict(Counter(complexity_levels)),
        "legal_domain_distribution": dict(Counter(legal_domains).most_common(20))
    }
    
    return {
        "total_summaries_analyzed": successful_count,
        "total_orders_analyzed": total_orders,
        "most_common_order": list(most_common_order),
        "most_common_order_frequency": most_common_frequency,
        "order_confidence_percentage": round(order_confidence, 1),
        "all_order_patterns": {str(k): v for k, v in order_patterns.most_common(20)},
        "section_position_analysis": dict(sorted_sections),
        "section_contents": dict(all_section_contents),
        "section_types": dict(all_section_types),
        "legal_terminology_analysis": {
            "total_terms": len(all_legal_terms),
            "unique_terms": len(set(all_legal_terms)),
            "most_common_terms": dict(legal_term_counts.most_common(50))
        },
        "characteristics_analysis": characteristics_stats
    }

def generate_comprehensive_taxonomy(analysis_data: Dict[str, Any]) -> Dict[str, Any]:
    """Genera taxonomía completa basada en TODOS los datos"""
    print("🎯 Generating comprehensive taxonomy from ALL data...")
    
    # Clasificar secciones por frecuencia
    primary_sections = []
    secondary_sections = []
    tertiary_sections = []
    
    for section, analysis in analysis_data["section_position_analysis"].items():
        frequency = analysis["frequency_percentage"]
        if frequency >= 80:
            primary_sections.append(section)
        elif frequency >= 50:
            secondary_sections.append(section)
        else:
            tertiary_sections.append(section)
    
    # Orden empírico basado en posición promedio
    empirical_order = [section for section, _ in analysis_data["section_position_analysis"].items()]
    
    # Crear taxonomía completa
    taxonomy = {
        "metadata": {
            "total_summaries_analyzed": analysis_data["total_summaries_analyzed"],
            "total_orders_analyzed": analysis_data["total_orders_analyzed"],
            "order_confidence": f"{analysis_data['order_confidence_percentage']}%",
            "analysis_scope": "ALL_SUMMARIES",
            "generation_method": "comprehensive_empirical_analysis"
        },
        "empirical_section_analysis": {
            "most_common_order": analysis_data["most_common_order"],
            "order_frequency": analysis_data["most_common_order_frequency"],
            "order_confidence": analysis_data["order_confidence_percentage"],
            "all_order_patterns": analysis_data["all_order_patterns"],
            "section_position_analysis": analysis_data["section_position_analysis"]
        },
        "comprehensive_taxonomy": {
            "section_classification": {
                "primary_sections": primary_sections,
                "secondary_sections": secondary_sections,
                "tertiary_sections": tertiary_sections
            },
            "typical_structure": {
                "empirical_order": empirical_order,
                "section_order": " → ".join(empirical_order),
                "section_relationships": f"Based on comprehensive analysis of {analysis_data['total_summaries_analyzed']} summaries with {analysis_data['order_confidence_percentage']}% following the most common pattern"
            },
            "linguistic_patterns": {
                "legal_terminology": analysis_data["legal_terminology_analysis"]["most_common_terms"],
                "total_legal_terms": analysis_data["legal_terminology_analysis"]["total_terms"],
                "unique_legal_terms": analysis_data["legal_terminology_analysis"]["unique_terms"]
            },
            "characteristics": {
                "length_statistics": analysis_data["characteristics_analysis"]["word_count_stats"],
                "sentence_statistics": analysis_data["characteristics_analysis"]["sentence_count_stats"],
                "complexity_distribution": analysis_data["characteristics_analysis"]["complexity_distribution"],
                "legal_domain_distribution": analysis_data["characteristics_analysis"]["legal_domain_distribution"]
            }
        }
    }
    
    return taxonomy

def main():
    """Función principal"""
    print("🔍 Comprehensive Taxonomy Analysis - ALL Summaries")
    
    # Configuración
    data_path = 'resultados/reference_summaries_analysis_full.jsonl'
    output_path = 'resultados/comprehensive_legal_taxonomy.json'
    
    # Cargar datos
    print("📚 Loading ALL JSONL data...")
    data = load_multiline_json(data_path)
    print(f"✅ Loaded {len(data)} records")
    
    if not data:
        print("❌ No data loaded. Exiting.")
        return
    
    # Analizar TODOS los resúmenes
    print("\n🚀 Analyzing ALL summaries...")
    print("=" * 60)
    
    analysis_data = analyze_all_summaries(data)
    print(f"✅ Comprehensive analysis completed")
    
    # Generar taxonomía completa
    comprehensive_taxonomy = generate_comprehensive_taxonomy(analysis_data)
    
    # Guardar resultados
    os.makedirs("resultados", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(comprehensive_taxonomy, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Comprehensive taxonomy saved to {output_path}")
    
    # Mostrar resultados
    print(f"\n🎉 Comprehensive Taxonomy Analysis completed!")
    print(f"   • Total summaries analyzed: {analysis_data['total_summaries_analyzed']}")
    print(f"   • Total orders analyzed: {analysis_data['total_orders_analyzed']}")
    print(f"   • Order confidence: {analysis_data['order_confidence_percentage']}%")
    print(f"   • Legal terms collected: {analysis_data['legal_terminology_analysis']['total_terms']}")
    print(f"   • Unique legal terms: {analysis_data['legal_terminology_analysis']['unique_terms']}")
    
    # Mostrar orden más común
    print(f"\n📋 Most common section order (ALL data):")
    for i, section in enumerate(analysis_data["most_common_order"], 1):
        print(f"   {i:2d}. {section}")
    
    # Mostrar secciones por clasificación
    print(f"\n📊 Section classification (ALL data):")
    print(f"   • Primary sections (≥80%): {len([s for s, a in analysis_data['section_position_analysis'].items() if a['frequency_percentage'] >= 80])}")
    print(f"   • Secondary sections (50-80%): {len([s for s, a in analysis_data['section_position_analysis'].items() if 50 <= a['frequency_percentage'] < 80])}")
    print(f"   • Tertiary sections (<50%): {len([s for s, a in analysis_data['section_position_analysis'].items() if a['frequency_percentage'] < 50])}")
    
    # Mostrar estadísticas de longitud
    word_stats = analysis_data["characteristics_analysis"]["word_count_stats"]
    print(f"\n📏 Length statistics (ALL data):")
    print(f"   • Average word count: {word_stats['avg']:.0f}")
    print(f"   • Range: {word_stats['min']:.0f} - {word_stats['max']:.0f}")
    print(f"   • Standard deviation: {word_stats['std']:.0f}")
    
    # Mostrar términos legales más comunes
    print(f"\n⚖️ Most common legal terms (ALL data):")
    for i, (term, count) in enumerate(list(analysis_data["legal_terminology_analysis"]["most_common_terms"].items())[:10], 1):
        print(f"   {i:2d}. {term}: {count}")

if __name__ == "__main__":
    main()
