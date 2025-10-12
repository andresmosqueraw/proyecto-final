import json
import os
from collections import defaultdict

def load_advanced_characteristics():
    """Carga las características avanzadas generadas"""
    try:
        with open('resultados/advanced_section_characteristics.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print("❌ Advanced characteristics file not found. Run advanced_section_analysis.py first.")
        return {}

def summarize_characteristics():
    """Resume todas las características disponibles"""
    data = load_advanced_characteristics()
    if not data:
        return
    
    print("🔍 CARACTERÍSTICAS Y PATRONES EXTRAÍBLES DE CADA SECCIÓN POR ÁREA DE DERECHO")
    print("=" * 80)
    
    # Obtener un dominio de ejemplo para mostrar la estructura
    example_domain = list(data.keys())[0]
    example_section = list(data[example_domain].keys())[0]
    example_data = data[example_domain][example_section]
    
    print(f"\n📊 ESTRUCTURA DE ANÁLISIS (ejemplo: {example_domain} - {example_section}):")
    print(f"   • Muestras analizadas: {example_data['sample_count']}")
    
    print(f"\n🔤 CARACTERÍSTICAS LINGÜÍSTICAS:")
    linguistic = example_data.get('linguistic_characteristics', {})
    for key, stats in linguistic.items():
        print(f"   • {key}:")
        print(f"     - Promedio: {stats['avg']}")
        print(f"     - Desviación estándar: {stats['std']}")
        print(f"     - Rango: {stats['min']} - {stats['max']}")
    
    print(f"\n🏗️ PATRONES ESTRUCTURALES:")
    structural = example_data.get('structural_patterns', {})
    for key, stats in structural.items():
        print(f"   • {key}:")
        print(f"     - Promedio: {stats['avg']}")
        print(f"     - Desviación estándar: {stats['std']}")
        print(f"     - Rango: {stats['min']} - {stats['max']}")
    
    print(f"\n🎯 TEMAS DE CONTENIDO:")
    content = example_data.get('content_themes', {})
    for key, stats in content.items():
        print(f"   • {key}:")
        print(f"     - Promedio: {stats['avg']}")
        print(f"     - Desviación estándar: {stats['std']}")
        print(f"     - Rango: {stats['min']} - {stats['max']}")
    
    print(f"\n📋 LISTA COMPLETA DE CARACTERÍSTICAS EXTRAÍBLES:")
    print("=" * 60)
    
    print(f"\n🔤 CARACTERÍSTICAS LINGÜÍSTICAS:")
    linguistic_features = [
        "word_count - Número total de palabras",
        "sentence_count - Número total de oraciones", 
        "avg_word_length - Longitud promedio de palabras",
        "avg_sentence_length - Longitud promedio de oraciones",
        "vocabulary_richness - Riqueza del vocabulario (palabras únicas/total)",
        "punctuation_density - Densidad de puntuación",
        "capitalized_words - Palabras con mayúscula inicial (nombres propios)",
        "all_caps_words - Palabras en mayúsculas (acrónimos)",
        "number_density - Densidad de números",
        "legal_connector_count - Conectores legales (however, therefore, etc.)",
        "citation_count - Número de citas [Case Name]",
        "quote_count - Número de comillas \"texto\"",
        "legal_term_density - Densidad de términos legales específicos"
    ]
    
    for feature in linguistic_features:
        print(f"   • {feature}")
    
    print(f"\n🏗️ PATRONES ESTRUCTURALES:")
    structural_features = [
        "paragraph_count - Número de párrafos",
        "bullet_points - Puntos con viñetas (•, -, *)",
        "numbered_lists - Listas numeradas (1., 2., etc.)",
        "structural_connector_count - Conectores estructurales (first, second, etc.)",
        "rhetorical_questions - Preguntas retóricas (?)",
        "emphasis_patterns - Patrones de énfasis (palabras en mayúsculas)"
    ]
    
    for feature in structural_features:
        print(f"   • {feature}")
    
    print(f"\n🎯 TEMAS DE CONTENIDO:")
    content_features = [
        "legal_themes - Temas legales específicos (constitutional, criminal, civil, etc.)",
        "court_mentions - Menciones de tribunales",
        "case_mentions - Menciones de casos",
        "party_mentions - Menciones de partes (plaintiff, defendant, etc.)",
        "procedural_terms - Términos procedimentales (filing, motion, hearing, etc.)"
    ]
    
    for feature in content_features:
        print(f"   • {feature}")
    
    print(f"\n📊 ESTADÍSTICAS CALCULADAS PARA CADA CARACTERÍSTICA:")
    print("   • Promedio (avg) - Valor promedio")
    print("   • Desviación estándar (std) - Variabilidad")
    print("   • Mínimo (min) - Valor más bajo")
    print("   • Máximo (max) - Valor más alto")
    print("   • Número de muestras (sample_count) - Cuántas secciones se analizaron")
    
    print(f"\n🎯 APLICACIONES PRÁCTICAS:")
    applications = [
        "🔍 Generación dirigida: Crear secciones con características específicas por dominio",
        "📏 Validación de calidad: Verificar si las secciones generadas tienen las características correctas",
        "📊 Análisis comparativo: Entender diferencias entre dominios legales",
        "🎯 Optimización de prompts: Ajustar prompts para generar contenido apropiado",
        "📈 Métricas de evaluación: Medir calidad de resúmenes generados",
        "🔬 Investigación lingüística: Estudiar patrones del lenguaje legal",
        "⚖️ Clasificación automática: Identificar tipo de caso por características",
        "📝 Mejora de redacción: Entender qué hace efectivo un resumen legal"
    ]
    
    for app in applications:
        print(f"   {app}")
    
    print(f"\n📈 EJEMPLOS DE DIFERENCIAS POR DOMINIO:")
    
    # Mostrar diferencias entre dominios
    domains_to_compare = ['Criminal Law', 'Family Law', 'Administrative Law']
    
    for domain in domains_to_compare:
        if domain in data:
            print(f"\n   🏛️ {domain}:")
            domain_data = data[domain]
            
            # Mostrar algunas secciones
            for section_name in list(domain_data.keys())[:3]:
                section_data = domain_data[section_name]
                linguistic = section_data.get('linguistic_characteristics', {})
                
                print(f"     • {section_name}:")
                if 'vocabulary_richness' in linguistic:
                    print(f"       - Riqueza vocabular: {linguistic['vocabulary_richness']['avg']:.3f}")
                if 'legal_term_density' in linguistic:
                    print(f"       - Densidad términos legales: {linguistic['legal_term_density']['avg']:.3f}")
                if 'avg_sentence_length' in linguistic:
                    print(f"       - Longitud promedio oraciones: {linguistic['avg_sentence_length']['avg']:.1f}")

if __name__ == "__main__":
    summarize_characteristics()
