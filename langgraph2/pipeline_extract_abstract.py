import os
from openai import AzureOpenAI
from dotenv import load_dotenv
load_dotenv()
import json
from pathlib import Path

# Configuración de Azure OpenAI
endpoint = "https://csbridgeopenai.openai.azure.com/"
model_name = "gpt-4o-mini"
deployment = "csbridge-gpt-4o-mini"
# Obtner llave desde archivo .env
subscription_key = os.getenv("AZURE_OPENAI_API_KEY")
api_version = "2024-02-15-preview"

client = AzureOpenAI(
    azure_endpoint=endpoint,
    api_key=subscription_key,
    api_version=api_version
)

pipeline_prompts = {
    "extraction": """You are an expert legal information extractor for Indian judgments.
Your task: extract structured information from the LEGAL JUDGMENT TEXT by copying literal segments and phrases.

CRITICAL INSTRUCTIONS FOR MAXIMUM ROUGE-L AND BLEU:
- COPY verbatim phrases and sentences from the original text
- DO NOT paraphrase or rephrase — extract exact textual segments
- Preserve original wording, terminology, and sentence structure
- Use literal quotes from the judgment for all fields
- Maintain exact punctuation, capitalization, and legal terminology

Required JSON schema (exact keys):
{
  "ID": "<use provided id when available or empty>",
  "Court": "", 
  "Date": "", 
  "Parties": { "Petitioner": [], "Respondent": [] },
  "Counsel": [],              # list of counsel names (verbatim from text)
  "ProceduralHistory": "",    # copy literal sentence(s) describing procedural background
  "Facts": [],                # array of verbatim sentences describing key facts
  "Issues": [],               # array of verbatim phrases/sentences stating legal questions
  "Arguments": [],            # array of verbatim sentences describing arguments
  "Decision": "",             # copy exact outcome statement from judgment
  "Reasoning": [],            # array of verbatim sentences explaining court's reasoning
  "Orders": "",               # copy exact operative orders/reliefs text
  "Citations": []             # list of exact case names / statutes as mentioned
}

IMPORTANT:
- Output MUST be valid JSON only
- Extract by COPYING literal text segments — do not summarize or paraphrase
- If a field is not present, use empty string or []
- Preserve exact names, dates, legal terms from the original judgment

LEGAL JUDGMENT TEXT:
{text}
""",
    "abstraction": """You are an expert legal summarizer optimized for MAXIMUM ROUGE-L and BLEU scores.

CRITICAL OPTIMIZATION STRATEGY:
- REUSE verbatim phrases and sentences from the extracted fields
- COPY literal n-grams (3-5+ word sequences) from the source text
- MINIMIZE paraphrasing — preserve original wording wherever possible
- MAINTAIN exact legal terminology, names, dates, and citations
- Build summary by CONCATENATING and ARRANGING literal text segments

Target specifications:
- Length: ~500 words (±25%)
- Sentence length: 27-32 words average
- Maximize lexical overlap with reference summaries
- Preserve chronological flow and judicial objectivity

ASSEMBLY INSTRUCTIONS:
1. Start with verbatim party names and court/date information
2. Incorporate literal sentences from Facts, Issues, Arguments
3. Copy exact Decision and Reasoning statements
4. Include verbatim Orders and Citations
5. Link segments with minimal connecting phrases (use "and", "while", "following", etc.)
6. DO NOT create new phrasings — recombine existing text

Input: Use the extracted fields below and REUSE their literal text.

{extracted_fields}

Generate a comprehensive legal summary by REUSING and ARRANGING the literal text segments above. Maximize word-for-word overlap while maintaining natural flow.
"""
}

config_dir = "config"
os.makedirs(config_dir, exist_ok=True)
with open(os.path.join(config_dir, "pipeline_prompts.json"), "w", encoding="utf-8") as f:
    json.dump(pipeline_prompts, f, ensure_ascii=False, indent=2)

print("✅ pipeline_prompts.json written to config/ (optimized for ROUGE-L and BLEU)")

# ✅ pipeline_prompts.json written to config/

def load_pipeline_prompt(key="extraction", config_path="config/pipeline_prompts.json"):
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return cfg.get(key, "")
    except Exception as e:
        print("Error loading pipeline prompt:", e)
        return ""

prompt_extraction = load_pipeline_prompt("extraction")
prompt_abstraction = load_pipeline_prompt("abstraction")


## Carga de Datos y Testing

# Carga tus datos y prueba los diferentes prompts para encontrar el que mejor funcione.


# CARGA DE DATOS
import pandas as pd

def load_legal_data(judgments_path, summaries_path):
    """Carga datos de juicios y resúmenes de referencia"""
    # Cargar juicios
    judgments = []
    with open(judgments_path, 'r', encoding='utf-8') as f:
        for line in f:
            judgments.append(json.loads(line.strip()))
    
    # Cargar resúmenes de referencia
    summaries = []
    with open(summaries_path, 'r', encoding='utf-8') as f:
        for line in f:
            summaries.append(json.loads(line.strip()))
    
    # Merge por ID
    df_judgments = pd.DataFrame(judgments)
    df_summaries = pd.DataFrame(summaries)
    df_merged = pd.merge(df_judgments, df_summaries, on='ID', suffixes=('_judgment', '_reference'))
    
    print(f"✅ Datos cargados: {len(df_merged)} casos pareados")
    return df_merged

# Cargar datos
df_data = load_legal_data('./datasets/train/train_judg.jsonl', './datasets/train/train_ref_summ.jsonl')

# Subset piloto para testing
ids_piloto = ['id_955', 'id_26', 'id_48', 'id_45', 'id_777', 'id_111', 'id_300', 'id_72']
df_piloto = df_data[df_data['ID'].isin(ids_piloto)].reset_index(drop=True)

print(f"🎯 Dataset piloto: {len(df_piloto)} casos para testing")

# ✅ Datos cargados: 1200 casos pareados
# 🎯 Dataset piloto: 8 casos para testing

def generate_summary(text, prompt_template, max_tokens=4096, temperature=0.3):
    """Genera un resumen usando Azure OpenAI GPT-4o-mini.

    This function is resilient to two call patterns:
    - prompt_template contains a "{text}" placeholder -> we replace it with `text`.
    - prompt_template does NOT contain "{text}" -> assume `text` is already the full prompt.
    """
    try:
        # Avoid using str.format on templates that include literal braces (JSON blocks).
        if "{text}" in prompt_template:
            # Use plain replace to avoid KeyError when template contains other braces
            formatted_prompt = prompt_template.replace("{text}", text)
        else:
            # Assume caller passed an already-formatted prompt in `text`.
            formatted_prompt = text

        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": "You are an expert legal document summarizer, specialized in Indian Legal System."},
                {"role": "user", "content": formatted_prompt}
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.3,
            frequency_penalty=0,
            presence_penalty=0
        )

        content = response.choices[0].message.content
        return content.strip() if content else None

    except Exception as e:
        print(f"Error: {str(e)}")
        return None


def extract_structured(text, case_id="", temperature=0.3, max_tokens=800):
    """
    Calls LLM to extract structured fields as JSON-like text.
    Returns raw string (model output) or None on failure.
    """
    tpl = prompt_extraction
    # Use safe replacement to avoid str.format interpreting braces in the JSON schema
    if "{text}" not in tpl:
        print("Extraction prompt malformed")
        return None
    try:
        # Replace the single {text} placeholder, do NOT use str.format
        formatted = tpl.replace("{text}", text)
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role":"system", "content":"You are a structured data extractor for legal judgments. Return only JSON or a JSON-like block."},
                {"role":"user", "content": formatted}
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
            frequency_penalty=0,
            presence_penalty=0
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("Empty model response")
        # Return raw string (let the abstraction step handle it)
        return content.strip()
    except Exception as e:
        print(f"⚠️ Extraction failed for ID={case_id}: {e}")
        # Save error/response for debugging
        try:
            os.makedirs("debug", exist_ok=True)
            err_path = os.path.join("debug", f"extraction_error_{case_id}.txt")
            with open(err_path, "w", encoding="utf-8") as fh:
                fh.write(str(e))
        except Exception:
            pass
        return None


def abstract_from_features(features_str, temperature=0.3, max_tokens=4096):
    """
    Given a raw string (model extractor output), build an input for the abstraction prompt
    and call the abstractive model. This simplified version assumes `features_str` is a
    string produced by `extract_structured` and does not attempt any JSON parsing.

    Returns summary string or None.
    """
    if not features_str:
        return None

    # Ensure the extractor output is a string
    if not isinstance(features_str, str):
        # Coerce to string for safety
        features_str = str(features_str)

    # Build prompt: put instructions first then the raw extracted block
    prompt_text = prompt_abstraction + "\n\nExtracted fields:\n" + features_str
    try:
        summary = generate_summary(prompt_text, prompt_template=prompt_abstraction, temperature=temperature, max_tokens=max_tokens)
        return summary.strip() if summary else None
    except Exception as e:
        print("⚠️ Abstraction (string-only) failed:", e)
        return None

# FUNCIONES DE EVALUACIÓN
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import numpy as np

def evaluate_summary(generated_summary, reference_summary):
    """Evalúa un resumen generado contra uno de referencia usando ROUGE y BLEU"""
    results = {}
    
    # ROUGE Scores
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = scorer.score(reference_summary, generated_summary)
    
    results['rouge1_f'] = rouge_scores['rouge1'].fmeasure
    results['rouge2_f'] = rouge_scores['rouge2'].fmeasure
    results['rougeL_f'] = rouge_scores['rougeL'].fmeasure
    
    # BLEU Score
    try:
        reference_tokens = reference_summary.lower().split()
        generated_tokens = generated_summary.lower().split()
        smoothing = SmoothingFunction().method1
        bleu_score = sentence_bleu([reference_tokens], generated_tokens, smoothing_function=smoothing)
        results['bleu'] = bleu_score
    except Exception:
        results['bleu'] = 0.0
    
    return results

def evaluate_multiple_summaries(generated_summaries, reference_summaries):
    """Evalúa múltiples resúmenes y calcula estadísticas"""
    all_results = []
    
    for gen_sum, ref_sum in zip(generated_summaries, reference_summaries):
        result = evaluate_summary(gen_sum, ref_sum)
        all_results.append(result)
    
    # Calcular promedios
    avg_results = {}
    for metric in ['rouge1_f', 'rouge2_f', 'rougeL_f', 'bleu']:
        scores = [r[metric] for r in all_results if r[metric] is not None]
        avg_results[f'{metric}_mean'] = np.mean(scores) if scores else 0.0
        avg_results[f'{metric}_std'] = np.std(scores) if scores else 0.0
    
    return avg_results, all_results

# GENERIC_100 - resumen genérico de fallback
GENERIC_100 = "This legal case involves judicial proceedings where the court examined the matter presented by the parties. The judgment addresses the legal arguments and evidence submitted during the hearing and provides a resolution based on applicable law."

# Definir pipeline estructurada con reintentos y guardado de fallos
def run_structured_pipeline(df_cases, sample_n=None, temperature_extr=0.0, temperature_abs=0.3, max_retries=2, output_jsonl="resultados/answer_pipeline_structured_full.jsonl"):
    """Ejecuta la pipeline sobre un DataFrame de casos y guarda JSONL, ZIP y listas de fallos."""
    import zipfile
    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)
    results = []
    failed_extract = []
    failed_abstract = []
    
    # Subset: todos si sample_n is None
    subset = df_cases if sample_n is None else (df_cases.head(sample_n) if hasattr(df_cases, "head") else df_cases[:sample_n])
    print(f"▶️ Running structured pipeline on {len(subset)} cases (sample_n={sample_n})")
    
    for i, row in subset.iterrows():
        case_id = row.get("ID") or f"idx_{i}"
        text = row.get("Judgment") or row.get("text") or ""
        print(f"  • {i+1}/{len(subset)} ID={case_id} ... ", end="")
        
        if not text.strip():
            print("no text -> fallback")
            final_summary = GENERIC_100
        else:
            # Extracción con reintentos simples
            raw_features = None
            for attempt in range(1, max_retries + 1):
                raw_features = extract_structured(text, case_id=case_id, temperature=temperature_extr)
                if raw_features:
                    break
            
            if not raw_features:
                failed_extract.append(case_id)
                raw_features = text[:4000]  # fallback: texto truncado
            
            # Abstracción con reintentos simples
            summary = None
            for attempt in range(1, max_retries + 1):
                summary = abstract_from_features(raw_features, temperature=temperature_abs)
                if summary:
                    break
            
            if not summary:
                failed_abstract.append(case_id)
                final_summary = GENERIC_100
            else:
                final_summary = summary
                print(f"ok ({len(final_summary.split())} words)")
        
        results.append({"ID": case_id, "Summary": final_summary})
    
    # Export JSONL
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for r in results:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")
    print(f"✅ Results written to {output_jsonl} ({len(results)} entries)")
    
    # Crear zip de entrega
    zipname = output_jsonl.replace(".jsonl", ".zip")
    with zipfile.ZipFile(zipname, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(output_jsonl, arcname="answer.jsonl")
    print(f"✅ Submission zip: {zipname}")
    
    # Guardar listas de fallos
    failed_extract_path = os.path.join(os.path.dirname(output_jsonl), "failed_extract_ids.txt")
    failed_abstract_path = os.path.join(os.path.dirname(output_jsonl), "failed_abstract_ids.txt")
    with open(failed_extract_path, "w", encoding="utf-8") as f:
        for fid in failed_extract:
            f.write(fid + "\n")
    with open(failed_abstract_path, "w", encoding="utf-8") as f:
        for fid in failed_abstract:
            f.write(fid + "\n")
    print(f"✅ Failed lists saved: {failed_extract_path}, {failed_abstract_path}")
    
    return results, {'failed_extract': len(failed_extract), 'failed_abstract': len(failed_abstract)}

# -----------------------
# Cargar validación y ejecutar pipeline (full)
# -----------------------
val_path = './datasets/validation/val_judg.jsonl'

def load_validation_data(validation_path):
    """Carga datos de validación - mismo estilo que pipeline_generate_validation_summaries.ipynb"""
    judgments = []
    with open(validation_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                judgments.append(json.loads(line.strip()))
    return pd.DataFrame(judgments)

df_validation = load_validation_data(val_path)
print(f"✅ Validation loaded: {len(df_validation)} cases")

# Ejecutar sobre toda la muestra de validación y guardar salidas
out_jsonl = 'resultados/answer_pipeline_structured_full.jsonl'
results_pipeline_full, fail_counts = run_structured_pipeline(
    df_validation, 
    sample_n=None, 
    temperature_extr=0.0, 
    temperature_abs=0.3, 
    max_retries=2, 
    output_jsonl=out_jsonl
)

print("\n🎉 Pipeline sobre validación completado.")
print(f"   • Output JSONL: {out_jsonl}")
print(f"   • Totales: {len(results_pipeline_full)} summaries generated")
print(f"   • Failed extract: {fail_counts['failed_extract']}, Failed abstract: {fail_counts['failed_abstract']}")


# ✅ Validation loaded: 200 cases
# ▶️ Running structured pipeline on 200 cases (sample_n=None)
#   • 1/200 ID=id_100 ... ok (373 words)
#   • 2/200 ID=id_1010 ... ok (336 words)
#   • 3/200 ID=id_1019 ... ok (400 words)
#   • 4/200 ID=id_1024 ... ok (435 words)
#   • 5/200 ID=id_1029 ... ok (365 words)
#   • 6/200 ID=id_1035 ... ok (376 words)
#   • 7/200 ID=id_1036 ... ok (384 words)
#   • 8/200 ID=id_1046 ... ok (409 words)
#   • 9/200 ID=id_1064 ... ok (416 words)
#   • 10/200 ID=id_1066 ... ok (341 words)
#   • 11/200 ID=id_109 ... ok (423 words)
#   • 12/200 ID=id_1112 ... ok (329 words)
#   • 13/200 ID=id_1126 ... ok (457 words)
#   • 14/200 ID=id_1131 ... ok (328 words)
#   • 15/200 ID=id_1133 ... ok (379 words)
#   • 16/200 ID=id_114 ... ok (380 words)
#   • 17/200 ID=id_1154 ... ok (522 words)
#   • 18/200 ID=id_1159 ... ⚠️ Extraction failed for ID=id_1159: Error code: 400 - {'error': {'message': "This model's maximum context length is 128000 tokens. However, your messages resulted in 151844 tokens. Please reduce the length of the messages.", 'type': 'invalid_request_error', 'param': 'messages', 'code': 'context_length_exceeded'}}
# ⚠️ Extraction failed for ID=id_1159: Error code: 400 - {'error': {'message': "This model's maximum context length is 128000 tokens. However, your messages resulted in 151844 tokens. Please reduce the length of the messages.", 'type': 'invalid_request_error', 'param': 'messages', 'code': 'context_length_exceeded'}}
# ok (464 words)
#   • 19/200 ID=id_1166 ... ok (291 words)
#   • 20/200 ID=id_1169 ... ok (421 words)
#   • 21/200 ID=id_1176 ... ok (320 words)
# ...
# 🎉 Pipeline sobre validación completado.
#    • Output JSONL: resultados/answer_pipeline_structured_full.jsonl
#    • Totales: 200 summaries generated
#    • Failed extract: 3, Failed abstract: 3
