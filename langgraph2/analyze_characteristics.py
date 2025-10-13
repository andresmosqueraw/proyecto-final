#!/usr/bin/env python3
"""
Análisis de características de resúmenes legales para optimización del pipeline
"""

import json
from collections import Counter, defaultdict
import numpy as np

def load_analysis_data(file_path):
    """Carga datos de análisis desde archivo JSON/JSONL"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
        # Intentar cargar como JSON simple
        try:
            data = json.loads(content)
            if isinstance(data, list):
                return data
            else:
                return [data]
        except json.JSONDecodeError:
            # Si falla, intentar como JSONL
            for line in content.split('\n'):
                if line.strip():
                    try:
                        data.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        continue
    return data

def analyze_section_types(analysis_data):
    """Analiza los tipos de secciones más comunes"""
    section_types = []
    section_names = []
    
    for item in analysis_data:
        if 'Sections' in item and 'sections' in item['Sections']:
            for section in item['Sections']['sections']:
                if 'type' in section:
                    section_types.append(section['type'])
                if 'name' in section:
                    section_names.append(section['name'])
    
    return Counter(section_types), Counter(section_names)

def analyze_section_content(analysis_data):
    """Analiza el contenido de las secciones más importantes"""
    content_analysis = {
        'case_info': [],
        'legal_issues': [],
        'arguments': [],
        'outcomes': [],
        'reasoning': []
    }
    
    for item in analysis_data:
        if 'Sections' in item and 'sections' in item['Sections']:
            for section in item['Sections']['sections']:
                if 'name' in section and 'content' in section:
                    name = section['name']
                    content = section['content']
                    
                    if 'Case Information' in name:
                        content_analysis['case_info'].append(content)
                    elif 'Legal Issues' in name:
                        content_analysis['legal_issues'].append(content)
                    elif 'Arguments' in name:
                        content_analysis['arguments'].append(content)
                    elif 'Decision/Outcome' in name:
                        content_analysis['outcomes'].append(content)
                    elif 'Reasoning' in name:
                        content_analysis['reasoning'].append(content)
    
    return content_analysis

def extract_common_phrases_from_sections(content_analysis):
    """Extrae frases comunes de cada tipo de sección"""
    common_phrases = {}
    
    for section_type, contents in content_analysis.items():
        if not contents:
            continue
            
        # Combinar todo el contenido de este tipo de sección
        all_content = ' '.join(contents)
        
        # Extraer frases de 3-5 palabras que aparecen frecuentemente
        words = all_content.split()
        phrase_counter = Counter()
        
        for n in range(3, 6):
            for i in range(len(words) - n + 1):
                phrase = ' '.join(words[i:i+n])
                phrase_counter[phrase] += 1
        
        # Filtrar frases que aparecen al menos 3 veces
        common_phrases[section_type] = {
            phrase: count for phrase, count in phrase_counter.items() 
            if count >= 3 and len(phrase) > 10
        }
    
    return common_phrases

def analyze_legal_terminology(content_analysis):
    """Analiza terminología legal específica"""
    legal_terms = []
    
    for section_type, contents in content_analysis.items():
        for content in contents:
            # Buscar términos legales específicos
            legal_terms.extend([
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
            ])
    
    return Counter(legal_terms)

def main():
    print("🔍 Analizando características de resúmenes legales...")
    
    # Cargar datos de análisis
    analysis_data = load_analysis_data('resultados/reference_summaries_analysis_full.jsonl')
    print(f"📊 Cargados {len(analysis_data)} análisis de resúmenes")
    
    # Analizar tipos de secciones
    print("\n📝 Analizando tipos de secciones...")
    section_types, section_names = analyze_section_types(analysis_data)
    
    print("   • Tipos de secciones más comunes:")
    for type_name, count in section_types.most_common(10):
        print(f"     - {type_name}: {count}")
    
    print("\n   • Nombres de secciones más comunes:")
    for name, count in section_names.most_common(10):
        print(f"     - {name}: {count}")
    
    # Analizar contenido de secciones
    print("\n📋 Analizando contenido de secciones...")
    content_analysis = analyze_section_content(analysis_data)
    
    for section_type, contents in content_analysis.items():
        print(f"   • {section_type}: {len(contents)} secciones")
    
    # Extraer frases comunes
    print("\n🔤 Extrayendo frases comunes por tipo de sección...")
    common_phrases = extract_common_phrases_from_sections(content_analysis)
    
    for section_type, phrases in common_phrases.items():
        if phrases:
            print(f"\n   • {section_type} - Top 5 frases comunes:")
            sorted_phrases = sorted(phrases.items(), key=lambda x: x[1], reverse=True)
            for phrase, count in sorted_phrases[:5]:
                print(f"     - ({count}x) {phrase[:80]}...")
    
    # Analizar terminología legal
    print("\n⚖️ Analizando terminología legal...")
    legal_terms = analyze_legal_terminology(content_analysis)
    
    print("   • Términos legales más comunes:")
    for term, count in legal_terms.most_common(10):
        print(f"     - {term}: {count}")
    
    # Guardar análisis
    analysis_results = {
        'section_types': dict(section_types.most_common(20)),
        'section_names': dict(section_names.most_common(20)),
        'content_analysis': {k: len(v) for k, v in content_analysis.items()},
        'common_phrases': common_phrases,
        'legal_terms': dict(legal_terms.most_common(20))
    }
    
    with open('characteristics_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(analysis_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Análisis guardado en characteristics_analysis.json")
    print("🎉 Análisis de características completado!")

if __name__ == "__main__":
    main()
