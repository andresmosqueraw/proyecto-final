import json
import os
from collections import defaultdict, Counter
from typing import Dict, List, Any
import numpy as np
import re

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

def analyze_section_lengths(section_content: str) -> Dict[str, float]:
    """Analiza la longitud de palabras y oraciones de una sección"""
    if not section_content or not isinstance(section_content, str):
        return {"avg_words": 0, "avg_words_per_sentence": 0, "sentence_count": 0}
    
    # Contar palabras
    words = section_content.split()
    word_count = len(words)
    
    # Contar oraciones (usando puntos, signos de exclamación e interrogación)
    sentences = re.split(r'[.!?]+', section_content)
    sentences = [s.strip() for s in sentences if s.strip()]
    sentence_count = len(sentences)
    
    # Calcular promedios
    avg_words = word_count
    avg_words_per_sentence = word_count / sentence_count if sentence_count > 0 else 0
    
    return {
        "avg_words": avg_words,
        "avg_words_per_sentence": round(avg_words_per_sentence, 2),
        "sentence_count": sentence_count
    }

def group_by_legal_domain(data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Agrupa los IDs por área de derecho y analiza patrones de secciones"""
    print("📋 Grouping IDs by legal domain and analyzing section patterns...")
    
    # Diccionarios para agrupar por área de derecho
    domain_groups = defaultdict(list)
    domain_section_orders = defaultdict(list)
    domain_section_contents = defaultdict(lambda: defaultdict(list))
    no_domain_ids = []
    no_domain_section_orders = []
    no_domain_section_contents = defaultdict(list)
    
    successful_count = 0
    total_count = len(data)
    
    for item in data:
        if isinstance(item, dict):
            # Extraer ID
            item_id = item.get("ID", "unknown")
            
            # Extraer área de derecho
            area_of_law = None
            if item.get("Characteristics") and "legal_domain" in item["Characteristics"]:
                legal_domain = item["Characteristics"]["legal_domain"]
                area_of_law = legal_domain.get("area_of_law", "")
            
            # Extraer orden de secciones y contenido
            section_order = []
            section_contents = {}
            if item.get("Sections") and "sections" in item["Sections"]:
                sections = item["Sections"]["sections"]
                if isinstance(sections, list):
                    for section in sections:
                        if isinstance(section, dict) and "name" in section:
                            section_name = section["name"]
                            section_content = section.get("content", "")
                            section_order.append(section_name)
                            section_contents[section_name] = section_content
            
            if area_of_law and area_of_law.strip():
                domain_groups[area_of_law].append(item_id)
                if section_order:
                    domain_section_orders[area_of_law].append(section_order)
                # Agregar contenido de secciones por dominio
                for section_name, content in section_contents.items():
                    domain_section_contents[area_of_law][section_name].append(content)
                successful_count += 1
            else:
                no_domain_ids.append(item_id)
                if section_order:
                    no_domain_section_orders.append(section_order)
                # Agregar contenido de secciones sin dominio
                for section_name, content in section_contents.items():
                    no_domain_section_contents[section_name].append(content)
    
    print(f"✅ Processed {successful_count} summaries with legal domain")
    print(f"✅ Found {len(domain_groups)} different legal domains")
    print(f"⚠️ {len(no_domain_ids)} summaries without legal domain")
    
    # Convertir a formato de salida
    result = {
        "metadata": {
            "total_summaries_processed": total_count,
            "summaries_with_legal_domain": successful_count,
            "summaries_without_legal_domain": len(no_domain_ids),
            "unique_legal_domains": len(domain_groups)
        },
        "legal_domain_groups": []
    }
    
    # Crear grupos ordenados por frecuencia
    sorted_domains = sorted(domain_groups.items(), key=lambda x: len(x[1]), reverse=True)
    
    for domain, ids in sorted_domains:
        # Analizar patrones de secciones para este dominio
        section_orders = domain_section_orders[domain]
        
        # Encontrar el orden más común
        order_patterns = Counter()
        for order in section_orders:
            if order:
                order_tuple = tuple(order)
                order_patterns[order_tuple] += 1
        
        most_common_order = order_patterns.most_common(1)[0][0] if order_patterns else []
        most_common_frequency = order_patterns.most_common(1)[0][1] if order_patterns else 0
        
        # Calcular confianza del orden
        total_orders = len(section_orders)
        order_confidence = (most_common_frequency / total_orders) * 100 if total_orders > 0 else 0
        
        # Analizar longitud de secciones para este dominio
        section_length_analysis = {}
        domain_contents = domain_section_contents[domain]
        
        for section_name in most_common_order:
            if section_name in domain_contents:
                contents = domain_contents[section_name]
                if contents:
                    # Calcular estadísticas de longitud para esta sección
                    word_counts = []
                    words_per_sentence = []
                    sentence_counts = []
                    
                    for content in contents:
                        analysis = analyze_section_lengths(content)
                        if analysis["avg_words"] > 0:
                            word_counts.append(analysis["avg_words"])
                            words_per_sentence.append(analysis["avg_words_per_sentence"])
                            sentence_counts.append(analysis["sentence_count"])
                    
                    if word_counts:
                        section_length_analysis[section_name] = {
                            "avg_words": round(np.mean(word_counts), 1),
                            "avg_words_per_sentence": round(np.mean(words_per_sentence), 1),
                            "avg_sentence_count": round(np.mean(sentence_counts), 1),
                            "samples_analyzed": len(word_counts)
                        }
        
        result["legal_domain_groups"].append({
            "area_of_law": domain,
            "IDs": ids,
            "count": len(ids),
            "section_analysis": {
                "most_common_order": list(most_common_order),
                "order_frequency": most_common_frequency,
                "order_confidence": round(order_confidence, 1),
                "total_orders_analyzed": total_orders,
                "all_order_patterns": {str(k): v for k, v in order_patterns.most_common(10)},
                "section_length_analysis": section_length_analysis
            }
        })
    
    # Agregar IDs sin dominio legal si existen
    if no_domain_ids:
        # Analizar patrones para IDs sin dominio
        order_patterns = Counter()
        for order in no_domain_section_orders:
            if order:
                order_tuple = tuple(order)
                order_patterns[order_tuple] += 1
        
        most_common_order = order_patterns.most_common(1)[0][0] if order_patterns else []
        most_common_frequency = order_patterns.most_common(1)[0][1] if order_patterns else 0
        
        total_orders = len(no_domain_section_orders)
        order_confidence = (most_common_frequency / total_orders) * 100 if total_orders > 0 else 0
        
        # Analizar longitud de secciones para IDs sin dominio
        section_length_analysis = {}
        
        for section_name in most_common_order:
            if section_name in no_domain_section_contents:
                contents = no_domain_section_contents[section_name]
                if contents:
                    # Calcular estadísticas de longitud para esta sección
                    word_counts = []
                    words_per_sentence = []
                    sentence_counts = []
                    
                    for content in contents:
                        analysis = analyze_section_lengths(content)
                        if analysis["avg_words"] > 0:
                            word_counts.append(analysis["avg_words"])
                            words_per_sentence.append(analysis["avg_words_per_sentence"])
                            sentence_counts.append(analysis["sentence_count"])
                    
                    if word_counts:
                        section_length_analysis[section_name] = {
                            "avg_words": round(np.mean(word_counts), 1),
                            "avg_words_per_sentence": round(np.mean(words_per_sentence), 1),
                            "avg_sentence_count": round(np.mean(sentence_counts), 1),
                            "samples_analyzed": len(word_counts)
                        }
        
        result["legal_domain_groups"].append({
            "area_of_law": "No Legal Domain Specified",
            "IDs": no_domain_ids,
            "count": len(no_domain_ids),
            "section_analysis": {
                "most_common_order": list(most_common_order),
                "order_frequency": most_common_frequency,
                "order_confidence": round(order_confidence, 1),
                "total_orders_analyzed": total_orders,
                "all_order_patterns": {str(k): v for k, v in order_patterns.most_common(10)},
                "section_length_analysis": section_length_analysis
            }
        })
    
    return result

def main():
    """Función principal"""
    print("🔍 Grouping IDs by Legal Domain")
    
    # Configuración
    data_path = 'resultados/reference_summaries_analysis_full.jsonl'
    output_path = 'resultados/ids_by_legal_domain.json'
    
    # Cargar datos
    print("📚 Loading JSONL data...")
    data = load_multiline_json(data_path)
    print(f"✅ Loaded {len(data)} records")
    
    if not data:
        print("❌ No data loaded. Exiting.")
        return
    
    # Agrupar por dominio legal
    print("\n🚀 Grouping by legal domain...")
    print("=" * 60)
    
    grouped_data = group_by_legal_domain(data)
    
    # Guardar resultados
    os.makedirs("resultados", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(grouped_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Grouped data saved to {output_path}")
    
    # Mostrar resultados
    print(f"\n🎉 Legal Domain Grouping completed!")
    print(f"   • Total summaries processed: {grouped_data['metadata']['total_summaries_processed']}")
    print(f"   • Summaries with legal domain: {grouped_data['metadata']['summaries_with_legal_domain']}")
    print(f"   • Unique legal domains: {grouped_data['metadata']['unique_legal_domains']}")
    
    # Mostrar los dominios legales más comunes
    print(f"\n📊 Legal domains by frequency:")
    for i, group in enumerate(grouped_data["legal_domain_groups"][:10], 1):
        print(f"   {i:2d}. {group['area_of_law']}: {group['count']} summaries")
    
    # Mostrar algunos IDs de ejemplo para cada dominio
    print(f"\n📋 Sample IDs by legal domain:")
    for group in grouped_data["legal_domain_groups"][:5]:
        print(f"   • {group['area_of_law']}: {group['count']} summaries")
        sample_ids = group['IDs'][:5]  # Primeros 5 IDs
        print(f"     Sample IDs: {', '.join(sample_ids)}")
        if len(group['IDs']) > 5:
            print(f"     ... and {len(group['IDs']) - 5} more")
    
    # Mostrar análisis de secciones para los dominios principales
    print(f"\n📊 Section analysis for top legal domains:")
    for group in grouped_data["legal_domain_groups"][:5]:
        if "section_analysis" in group:
            analysis = group["section_analysis"]
            print(f"   • {group['area_of_law']}:")
            print(f"     - Most common order: {' → '.join(analysis['most_common_order'])}")
            print(f"     - Order confidence: {analysis['order_confidence']}%")
            print(f"     - Orders analyzed: {analysis['total_orders_analyzed']}")
            if analysis['all_order_patterns']:
                print(f"     - Total patterns: {len(analysis['all_order_patterns'])}")
            
            # Mostrar análisis de longitud de secciones
            if "section_length_analysis" in analysis:
                print(f"     - Section length analysis:")
                for section_name, length_data in analysis["section_length_analysis"].items():
                    print(f"       • {section_name}: {length_data['avg_words']} words, {length_data['avg_words_per_sentence']} words/sentence ({length_data['samples_analyzed']} samples)")

if __name__ == "__main__":
    main()
