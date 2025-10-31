"""
Utils Package - Utilidades para Procesamiento de Textos Legales
================================================================

Este paquete proporciona utilidades para el procesamiento de documentos legales,
especialmente para evitar problemas con filtros de contenido de APIs.

Módulos disponibles:
- text_sanitizer: Sanitización de términos sensibles en textos legales
"""

from .text_sanitizer import (
    LegalTextSanitizer,
    sanitize_legal_text,
    get_sanitizer
)

__all__ = [
    'LegalTextSanitizer',
    'sanitize_legal_text',
    'get_sanitizer',
]

__version__ = '1.0.0'
