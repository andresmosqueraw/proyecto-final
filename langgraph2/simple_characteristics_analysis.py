#!/usr/bin/env python3
"""
Análisis simple de características de resúmenes legales
"""

import json
from collections import Counter
import re

def analyze_characteristics():
    """Analiza las características del archivo de análisis"""
    print("🔍 Analizando características de resúmenes legales...")
    
    # Leer el archivo línea por línea para encontrar patrones
    section_types = []
    section_names = []
    legal_phrases = []
    
    with open('resultados/reference_summaries_analysis_full.jsonl', 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            if line_num > 1000:  # Limitar para análisis rápido
                break
                
            if '"type":' in line:
                # Extraer tipo de sección
                match = re.search(r'"type":\s*"([^"]+)"', line)
                if match:
                    section_types.append(match.group(1))
            
            if '"name":' in line:
                # Extraer nombre de sección
                match = re.search(r'"name":\s*"([^"]+)"', line)
                if match:
                    section_names.append(match.group(1))
            
            if '"content":' in line:
                # Extraer contenido y buscar frases legales
                match = re.search(r'"content":\s*"([^"]+)"', line)
                if match:
                    content = match.group(1)
                    
                    # Buscar frases legales específicas
                    legal_patterns = [
                        'The Court observed that',
                        'The Court held that',
                        'The Court further noted that',
                        'A bench of Justices',
                        'Senior Advocate',
                        'anticipatory bail',
                        'writ petition',
                        'High Court',
                        'Supreme Court',
                        'represented',
                        'The Court directed',
                        'The Court ordered',
                        'The Court granted',
                        'The Court dismissed',
                        'The Court allowed',
                        'The Court rejected',
                        'The Court quashed',
                        'The Court stayed'
                    ]
                    
                    for pattern in legal_patterns:
                        if pattern in content:
                            legal_phrases.append(pattern)
    
    # Analizar resultados
    print(f"📊 Analizados {line_num} líneas")
    
    print("\n📝 Tipos de secciones más comunes:")
    type_counter = Counter(section_types)
    for type_name, count in type_counter.most_common(10):
        print(f"   • {type_name}: {count}")
    
    print("\n📋 Nombres de secciones más comunes:")
    name_counter = Counter(section_names)
    for name, count in name_counter.most_common(10):
        print(f"   • {name}: {count}")
    
    print("\n⚖️ Frases legales más comunes:")
    phrase_counter = Counter(legal_phrases)
    for phrase, count in phrase_counter.most_common(10):
        print(f"   • {phrase}: {count}")
    
    # Guardar resultados
    results = {
        'section_types': dict(type_counter.most_common(20)),
        'section_names': dict(name_counter.most_common(20)),
        'legal_phrases': dict(phrase_counter.most_common(20))
    }
    
    with open('simple_characteristics_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Análisis guardado en simple_characteristics_analysis.json")
    print("🎉 Análisis completado!")
    
    return results

if __name__ == "__main__":
    analyze_characteristics()
