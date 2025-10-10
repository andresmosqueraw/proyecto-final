import os
from openai import AzureOpenAI
from dotenv import load_dotenv
load_dotenv()
import json
from pathlib import Path
import pandas as pd
import numpy as np

# Configuración de Azure OpenAI
endpoint = "https://csbridgeopenai.openai.azure.com/"
model_name = "gpt-4o-mini"
deployment = "csbridge-gpt-4o-mini"
subscription_key = os.getenv("AZURE_OPENAI_API_KEY")
api_version = "2024-02-15-preview"

client = AzureOpenAI(
    azure_endpoint=endpoint,
    api_key=subscription_key,
    api_version=api_version
)

# Prompts (mismos que el original)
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
{text}""",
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

Generate a comprehensive legal summary by REUSING and ARRANGING the literal text segments above. Maximize word-for-word overlap while maintaining natural flow."""
}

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

def generate_summary(text, prompt_template, max_tokens=4096, temperature=0.3):
    """Genera un resumen usando Azure OpenAI GPT-4o-mini."""
    try:
        if "{text}" in prompt_template:
            formatted_prompt = prompt_template.replace("{text}", text)
        else:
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
    """Extrae campos estructurados del texto legal"""
    tpl = pipeline_prompts["extraction"]
    if "{text}" not in tpl:
        print("Extraction prompt malformed")
        return None
    try:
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
        return content.strip()
    except Exception as e:
        print(f"⚠️ Extraction failed for ID={case_id}: {e}")
        return None

def abstract_from_features(features_str, temperature=0.3, max_tokens=4096):
    """Genera resumen abstractivo a partir de campos extraídos"""
    if not features_str:
        return None

    if not isinstance(features_str, str):
        features_str = str(features_str)

    prompt_text = pipeline_prompts["abstraction"] + "\n\nExtracted fields:\n" + features_str
    try:
        summary = generate_summary(prompt_text, prompt_template=pipeline_prompts["abstraction"], temperature=temperature, max_tokens=max_tokens)
        return summary.strip() if summary else None
    except Exception as e:
        print("⚠️ Abstraction failed:", e)
        return None

# Evaluación ROUGE/BLEU
def evaluate_summary(generated_summary, reference_summary):
    """Evalúa un resumen generado contra uno de referencia usando ROUGE y BLEU"""
    try:
        from rouge_score import rouge_scorer
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        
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
        
    except ImportError as e:
        print(f"⚠️ Evaluation libraries not available: {e}")
        return {'rouge1_f': 0.0, 'rouge2_f': 0.0, 'rougeL_f': 0.0, 'bleu': 0.0}

def run_original_pipeline_test(df_cases, sample_n=2):
    """Ejecuta el pipeline original sobre un subset de casos"""
    GENERIC_100 = "This legal case involves judicial proceedings where the court examined the matter presented by the parties. The judgment addresses the legal arguments and evidence submitted during the hearing and provides a resolution based on applicable law."
    
    results = []
    failed_extract = []
    failed_abstract = []
    evaluation_results = []
    
    # Subset: solo los primeros casos
    subset = df_cases.head(sample_n)
    print(f"▶️ Running original pipeline on {len(subset)} cases")
    
    for i, row in subset.iterrows():
        case_id = row.get("ID") or f"idx_{i}"
        text = row.get("Judgment") or row.get("text") or ""
        reference_summary = row.get("Summary", "")
        
        print(f"  • {i+1}/{len(subset)} ID={case_id} ... ", end="")
        
        if not text.strip():
            print("no text -> fallback")
            final_summary = GENERIC_100
        else:
            # Extracción
            raw_features = extract_structured(text, case_id=case_id, temperature=0.0)
            
            if not raw_features:
                failed_extract.append(case_id)
                raw_features = text[:4000]  # fallback: texto truncado
            
            # Abstracción
            summary = abstract_from_features(raw_features, temperature=0.3)
            
            if not summary:
                failed_abstract.append(case_id)
                final_summary = GENERIC_100
            else:
                final_summary = summary
                print(f"ok ({len(final_summary.split())} words)")
        
        results.append({"ID": case_id, "Summary": final_summary})
        
        # Evaluación si hay referencia
        if reference_summary and final_summary != GENERIC_100:
            print(f"   📊 Evaluating against reference...")
            eval_result = evaluate_summary(final_summary, reference_summary)
            evaluation_results.append({
                "ID": case_id,
                "rouge1_f": eval_result["rouge1_f"],
                "rouge2_f": eval_result["rouge2_f"],
                "rougeL_f": eval_result["rougeL_f"],
                "bleu": eval_result["bleu"]
            })
            print(f"   📈 ROUGE-L: {eval_result['rougeL_f']:.3f}, BLEU: {eval_result['bleu']:.3f}")
    
    # Calcular métricas promedio
    if evaluation_results:
        print(f"\n📊 EVALUATION RESULTS:")
        print(f"   • Cases evaluated: {len(evaluation_results)}")
        
        avg_rouge1 = np.mean([r["rouge1_f"] for r in evaluation_results])
        avg_rouge2 = np.mean([r["rouge2_f"] for r in evaluation_results])
        avg_rougeL = np.mean([r["rougeL_f"] for r in evaluation_results])
        avg_bleu = np.mean([r["bleu"] for r in evaluation_results])
        
        print(f"   • ROUGE-1: {avg_rouge1:.3f}")
        print(f"   • ROUGE-2: {avg_rouge2:.3f}")
        print(f"   • ROUGE-L: {avg_rougeL:.3f}")
        print(f"   • BLEU: {avg_bleu:.3f}")
        
        # Guardar resultados de evaluación
        eval_path = "resultados/answer_original_test_evaluation.jsonl"
        os.makedirs("resultados", exist_ok=True)
        with open(eval_path, "w", encoding="utf-8") as f:
            for eval_result in evaluation_results:
                json.dump(eval_result, f, ensure_ascii=False)
                f.write("\n")
        print(f"   • Evaluation results saved to: {eval_path}")
    
    # Export JSONL
    output_jsonl = "resultados/answer_original_test.jsonl"
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for r in results:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")
    print(f"✅ Results written to {output_jsonl} ({len(results)} entries)")
    
    print(f"\n🎉 Original Pipeline completed!")
    print(f"   • Output: {output_jsonl}")
    print(f"   • Total cases: {len(results)}")
    print(f"   • Failed extract: {len(failed_extract)}, Failed abstract: {len(failed_abstract)}")
    print(f"   • Success Rate: {((len(results) - len(failed_extract) - len(failed_abstract)) / len(results) * 100):.1f}%")
    
    return results, evaluation_results

if __name__ == "__main__":
    # Cargar datos
    df_data = load_legal_data('../datasets/train/train_judg.jsonl', '../datasets/train/train_ref_summ.jsonl')
    
    # Probar con solo 2 casos
    results, evaluation_results = run_original_pipeline_test(df_data, sample_n=2)
