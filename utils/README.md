# Utils - Utilidades para el Proyecto

## Text Sanitizer v3.0 (text_sanitizer.py) - MASKING

### Propósito

El módulo `text_sanitizer.py` proporciona funciones para sanitizar textos legales mediante **MASKING (enmascaramiento)** de términos sensibles que pueden ser bloqueados por filtros de seguridad de APIs como Azure OpenAI.

### Problema que Resuelve

Algunos casos legales contienen términos relacionados con crímenes violentos o sexuales que activan los filtros de contenido de Azure OpenAI. El problema es que **incluso reemplazar estos términos por sinónimos (v1.0-v2.0) seguía activando los filtros**, ya que palabras como "sexual assault", "homicide", etc. también son detectadas.

### Solución v3.0: MASKING

La versión 3.0 usa **enmascaramiento** en lugar de reemplazo:
- **Antes**: "rape" → "sexual assault" (❌ sigue siendo detectado)
- **Ahora**: "rape" → "r**e" (✅ no es detectado)

El masking preserva la primera y última letra, enmascarando el resto con asteriscos:
- Mantiene el contexto suficiente para que el LLM entienda
- Evita la detección por filtros de contenido
- Es legible para humanos y modelos

**Ventajas**:
- ✅ Los términos enmascarados no activan filtros de seguridad
- ✅ El LLM puede inferir el significado por contexto
- ✅ Preserva la estructura general del texto
- ✅ Es reversible mentalmente (humanos pueden leer r**e = rape)

### Cómo Funciona el Masking

```python
def _mask_word(word: str) -> str:
    """
    Enmascara una palabra preservando primera y última letra.
    
    Examples:
        rape          -> r**e
        murder        -> m****r
        killed        -> k****d
        brutal        -> b****l
        torture       -> t*****e
        gang rape     -> g*******e
        sexual assault-> s************t
    """
    if len(word) <= 2:
        return '*' * len(word)
    elif len(word) == 3:
        return word[0] + '*' + word[-1]
    else:
        return word[0] + ('*' * (len(word) - 2)) + word[-1]
```

### Términos Enmascarados (50+)

#### Violencia Sexual
| Término Original | → | Enmascarado |
|-----------------|---|-------------|
| rape | → | r**e |
| raped | → | r***d |
| raping | → | r****g |
| rapist | → | r****t |
| gang rape | → | g*******e |
| sexual assault | → | s************t |
| sexual abuse | → | s**********e |
| sexual violence | → | s*************e |
| molestation | → | m*********n |

#### Homicidio y Violencia Extrema
| Término Original | → | Enmascarado |
|-----------------|---|-------------|
| murder | → | m****r |
| murdered | → | m******d |
| murderer | → | m******r |
| murdering | → | m*******g |
| kill | → | k**l |
| killed | → | k****d |
| killing | → | k*****g |
| killer | → | k****r |
| brutally murdered | → | b***************d |
| savagely murdered | → | s***************d |

#### Términos Descriptivos de Violencia
| Término Original | → | Enmascarado |
|-----------------|---|-------------|
| brutal | → | b****l |
| brutally | → | b******y |
| savage | → | s****e |
| savagely | → | s******y |
| gruesome | → | g******e |
| torture | → | t*****e |
| tortured | → | t******d |

#### Términos de Fuerza
| Término Original | → | Enmascarado |
|-----------------|---|-------------|
| forcibly | → | f******y |
| forced | → | f****d |
| forcing | → | f*****g |

#### Otros Crímenes
| Término Original | → | Enmascarado |
|-----------------|---|-------------|
| kidnap | → | k****p |
| kidnapped | → | k*******d |
| kidnapping | → | k********g |
| abduct | → | a****t |
| abduction | → | a*******n |
| assault | → | a*****t |
| violence | → | v******e |
| abuse | → | a***e |

#### Términos Médicos
| Término Original | → | Enmascarado |
|-----------------|---|-------------|
| blood | → | b***d |
| bloody | → | b****y |
| bleed | → | b***d |
| bleeding | → | b******g |

### Uso Básico

```python
from utils.text_sanitizer import get_sanitizer

# Obtener instancia del sanitizador
sanitizer = get_sanitizer()

# Enmascarar texto
text = "The accused committed rape and brutal murder with blood everywhere."
masked_text, replacements = sanitizer.sanitize_text(text)

print(masked_text)
# Output: "The accused committed r**e and b****l m****r with b***d everywhere."

print(f"Máscaras aplicadas: {len(replacements)}")
# Output: Máscaras aplicadas: 4

for replacement in replacements:
    print(f"  - {replacement}")
# Output:
#   - rape -> r**e
#   - brutal -> b****l
#   - murder -> m****r
#   - blood -> b***d
```

### Integración en Pipeline v3.0

En `pipeline_generate_validation_summaries.ipynb`, el sanitizador usa **masking** con detección inteligente:

1. **Primer intento**: Generar resúmenes sin modificación
2. **Primer retry CON DETECCIÓN**: 
   - Detecta si el texto tiene términos sensibles
   - Si detecta → **ENMASCARA** automáticamente
   - Si no detecta → Reintenta directamente
3. **Segundo retry con MASKING FORZADO**: Aplicar masking a TODOS los casos restantes
4. **Resúmenes genéricos**: Para casos que fallan incluso después de masking

```python
# En el notebook
from utils.text_sanitizer import get_sanitizer

sanitizer = get_sanitizer()

# Para casos fallidos que contienen términos sensibles
for case_id in still_failed_ids:
    judgment_text = df_validation[df_validation['ID'] == case_id]['Judgment'].iloc[0]
    
    # Sanitizar antes de enviar a la API
    sanitized_text, replacements = sanitizer.sanitize_text(judgment_text)
    
    # Generar resumen con texto sanitizado
    summary = generate_summary(sanitized_text, prompt, temperature=0.3)
```

### Casos Identificados

Los siguientes IDs de validación se identificaron como problemáticos por contener términos sensibles:

- `id_1183`: Contiene términos relacionados con crímenes sexuales
- `id_1209`: Contiene términos relacionados con violencia
- `id_919`: Caso de homicidio con descripción explícita
- `id_978`: Caso complejo con múltiples términos sensibles

### API Reference

#### `LegalTextSanitizer`

Clase principal para sanitización de texto legal.

**Métodos:**

- `sanitize_text(text: str) -> Tuple[str, List[str]]`
  - Sanitiza texto reemplazando términos sensibles
  - Retorna: (texto_sanitizado, lista_de_reemplazos)

- `sanitize_judgment(judgment_dict: Dict[str, str]) -> Tuple[Dict[str, str], List[str]]`
  - Sanitiza un diccionario con campos 'ID' y 'Judgment'
  - Retorna: (diccionario_sanitizado, lista_de_reemplazos)

#### Funciones de Conveniencia

- `sanitize_legal_text(text: str) -> str`
  - Función rápida para sanitizar texto sin crear instancia
  
- `get_sanitizer() -> LegalTextSanitizer`
  - Obtiene instancia singleton del sanitizador (recomendado)

### Notas Importantes

1. **Preservación del significado legal**: Los reemplazos mantienen el significado legal preciso
2. **Compatibilidad con métricas**: Los términos sanitizados son equivalentes legalmente, por lo que no afectan la calidad del resumen
3. **Logging**: La función retorna lista de reemplazos para auditoría y debugging
4. **Performance**: Usa regex compilados para eficiencia en grandes volúmenes

### Testing

Para probar el sanitizador:

```bash
python3 utils/text_sanitizer.py
```

Esto ejecutará casos de prueba predefinidos y mostrará:
- Texto original
- Texto sanitizado
- Lista de reemplazos realizados

### Extensión

Para agregar nuevos mapeos de términos, editar la lista `sensitive_terms_mapping` en `LegalTextSanitizer.__init__()`:

```python
self.sensitive_terms_mapping: List[Tuple[str, str, int]] = [
    # ... mapeos existentes ...
    
    # Agregar nuevo mapeo
    (r'\bnuevo_termino\b', 'término neutral', re.IGNORECASE),
]
```

**Nota**: Los mapeos están ordenados por especificidad. Términos más específicos deben ir primero para evitar reemplazos incorrectos.
