#!/usr/bin/env python3
"""
Análisis exhaustivo de patrones en resúmenes legales de referencia
"""

import json
import re
from collections import Counter, defaultdict
import numpy as np

def load_data(file_path):
    """Carga datos desde archivo JSONL"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data

def analyze_sentence_patterns(summaries):
    """Analiza patrones en las oraciones de los resúmenes"""
    patterns = {
        'court_mentions': [],
        'date_patterns': [],
        'case_citations': [],
        'legal_phrases': [],
        'outcome_phrases': [],
        'representation_phrases': []
    }
    
    for summary in summaries:
        text = summary['Summary']
        sentences = text.split('. ')
        
        for sentence in sentences:
            # Patrones de cortes
            if re.search(r'The \w+ (High Court|Supreme Court)', sentence):
                patterns['court_mentions'].append(sentence)
            
            # Patrones de fechas
            if re.search(r'(on \w+|\w+ \d{1,2}|\d{4})', sentence):
                patterns['date_patterns'].append(sentence)
            
            # Patrones de citas de casos
            if re.search(r'\[.*? v\. .*?\]', sentence):
                patterns['case_citations'].append(sentence)
            
            # Frases legales comunes
            legal_phrases = [
                'The Court observed that',
                'The Court held that',
                'The Court further noted that',
                'The Court directed',
                'The Court ordered',
                'A bench of Justices',
                'Senior Advocate',
                'anticipatory bail',
                'writ petition',
                'High Court',
                'Supreme Court'
            ]
            
            for phrase in legal_phrases:
                if phrase in sentence:
                    patterns['legal_phrases'].append(sentence)
            
            # Frases de resultado
            if any(word in sentence.lower() for word in ['granted', 'dismissed', 'allowed', 'rejected', 'quashed', 'stayed']):
                patterns['outcome_phrases'].append(sentence)
            
            # Frases de representación
            if 'represented' in sentence or 'appeared for' in sentence:
                patterns['representation_phrases'].append(sentence)
    
    return patterns

def analyze_word_frequencies(summaries):
    """Analiza frecuencias de palabras en los resúmenes"""
    all_text = ' '.join([s['Summary'] for s in summaries])
    
    # Limpiar y tokenizar
    words = re.findall(r'\b\w+\b', all_text.lower())
    
    # Filtrar palabras comunes
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}
    
    filtered_words = [w for w in words if w not in stop_words and len(w) > 2]
    
    return Counter(filtered_words)

def analyze_sentence_structures(summaries):
    """Analiza estructuras de oraciones"""
    structures = {
        'opening_patterns': [],
        'court_action_patterns': [],
        'reasoning_patterns': [],
        'outcome_patterns': [],
        'representation_patterns': []
    }
    
    for summary in summaries:
        text = summary['Summary']
        sentences = text.split('. ')
        
        # Patrón de apertura (primera oración)
        if sentences:
            structures['opening_patterns'].append(sentences[0])
        
        # Patrones de acción de la corte
        for sentence in sentences:
            if any(phrase in sentence for phrase in ['The Court', 'A bench', 'Justice', 'Justices']):
                structures['court_action_patterns'].append(sentence)
        
        # Patrones de razonamiento
        for sentence in sentences:
            if any(phrase in sentence for phrase in ['observed', 'noted', 'held', 'said', 'remarked']):
                structures['reasoning_patterns'].append(sentence)
        
        # Patrones de resultado
        for sentence in sentences:
            if any(word in sentence.lower() for word in ['granted', 'dismissed', 'allowed', 'rejected', 'quashed', 'stayed', 'ordered', 'directed']):
                structures['outcome_patterns'].append(sentence)
        
        # Patrones de representación (últimas oraciones)
        if len(sentences) > 1:
            structures['representation_patterns'].extend(sentences[-2:])
    
    return structures

def extract_common_phrases(summaries, min_freq=3):
    """Extrae frases comunes que aparecen frecuentemente"""
    phrase_counter = Counter()
    
    for summary in summaries:
        text = summary['Summary']
        
        # Extraer n-gramas de 2-5 palabras
        words = text.split()
        for n in range(2, 6):
            for i in range(len(words) - n + 1):
                phrase = ' '.join(words[i:i+n])
                phrase_counter[phrase] += 1
    
    # Filtrar frases que aparecen al menos min_freq veces
    common_phrases = {phrase: count for phrase, count in phrase_counter.items() if count >= min_freq}
    
    return common_phrases

def main():
    print("🔍 Análisis exhaustivo de patrones en resúmenes legales...")
    
    # Cargar datos
    ref_summaries = load_data('../datasets/train/train_ref_summ.jsonl')
    print(f"📊 Cargados {len(ref_summaries)} resúmenes de referencia")
    
    # Análisis de patrones de oraciones
    print("\n📝 Analizando patrones de oraciones...")
    patterns = analyze_sentence_patterns(ref_summaries)
    
    print(f"   • Menciones de cortes: {len(patterns['court_mentions'])}")
    print(f"   • Patrones de fechas: {len(patterns['date_patterns'])}")
    print(f"   • Citas de casos: {len(patterns['case_citations'])}")
    print(f"   • Frases legales: {len(patterns['legal_phrases'])}")
    print(f"   • Frases de resultado: {len(patterns['outcome_phrases'])}")
    print(f"   • Frases de representación: {len(patterns['representation_phrases'])}")
    
    # Análisis de frecuencias de palabras
    print("\n📊 Analizando frecuencias de palabras...")
    word_freqs = analyze_word_frequencies(ref_summaries)
    top_words = word_freqs.most_common(20)
    print("   • Top 20 palabras más frecuentes:")
    for word, count in top_words:
        print(f"     - {word}: {count}")
    
    # Análisis de estructuras de oraciones
    print("\n🏗️ Analizando estructuras de oraciones...")
    structures = analyze_sentence_structures(ref_summaries)
    
    print(f"   • Patrones de apertura: {len(structures['opening_patterns'])}")
    print(f"   • Patrones de acción de corte: {len(structures['court_action_patterns'])}")
    print(f"   • Patrones de razonamiento: {len(structures['reasoning_patterns'])}")
    print(f"   • Patrones de resultado: {len(structures['outcome_patterns'])}")
    print(f"   • Patrones de representación: {len(structures['representation_patterns'])}")
    
    # Mostrar ejemplos de patrones más comunes
    print("\n📋 Ejemplos de patrones de apertura más comunes:")
    opening_counter = Counter(structures['opening_patterns'])
    for pattern, count in opening_counter.most_common(5):
        print(f"   • ({count}x) {pattern[:100]}...")
    
    print("\n📋 Ejemplos de frases legales más comunes:")
    legal_counter = Counter(patterns['legal_phrases'])
    for phrase, count in legal_counter.most_common(5):
        print(f"   • ({count}x) {phrase[:100]}...")
    
    # Análisis de frases comunes
    print("\n🔤 Analizando frases comunes...")
    common_phrases = extract_common_phrases(ref_summaries, min_freq=5)
    print(f"   • {len(common_phrases)} frases aparecen 5+ veces")
    
    # Mostrar frases más comunes
    sorted_phrases = sorted(common_phrases.items(), key=lambda x: x[1], reverse=True)
    print("   • Top 10 frases más comunes:")
    for phrase, count in sorted_phrases[:10]:
        print(f"     - ({count}x) {phrase}")
    
    # Análisis de longitud
    print("\n📏 Analizando longitudes...")
    lengths = [len(s['Summary'].split()) for s in ref_summaries]
    print(f"   • Longitud promedio: {np.mean(lengths):.1f} palabras")
    print(f"   • Longitud mediana: {np.median(lengths):.1f} palabras")
    print(f"   • Rango: {min(lengths)} - {max(lengths)} palabras")
    
    # Guardar análisis
    analysis_results = {
        'patterns': patterns,
        'word_frequencies': dict(word_freqs.most_common(50)),
        'structures': structures,
        'common_phrases': dict(sorted_phrases[:50]),
        'length_stats': {
            'mean': np.mean(lengths),
            'median': np.median(lengths),
            'min': min(lengths),
            'max': max(lengths)
        }
    }
    
    with open('pattern_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(analysis_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Análisis guardado en pattern_analysis.json")
    print("🎉 Análisis completado!")

if __name__ == "__main__":
    main()
