"""LLM-based paper summarization via Ollama with Mistral 7B

Mistral 7B is recommended for RAG systems:
- Better instruction following for structured summaries
- Longer context window (8K tokens)
- Faster inference than larger models
- Optimized for information extraction and summarization

Configure in .env:
  LLM_MODEL=mistral
  LLM_SERVER_URL=http://localhost:11434
"""
import requests
from config.settings import LLM_SERVER_URL, LLM_MODEL, LLM_MAX_TOKENS

class SummaryGenerator:
    def __init__(self):
        self.url = f"{LLM_SERVER_URL.rstrip('/')}/api/generate"
        self.model = LLM_MODEL

    def summarize_paper(self, paper_text: str, paper_title: str = "Paper") -> dict:
        """Structured paper summary: Overview, Method, Experiments (all in English)"""
        
        overview_prompt = f"""Read this paper and summarize its main contribution in 8-10 sentences.

Title: {paper_title}
Content: {paper_text}

Write about:
- What problem or challenge does this paper address?
- What is the core technical approach or solution?
- What are the main results or findings?
- What makes this work novel or different?

Rules:
- Report only what the paper actually says
- Use technical terms from the paper
- If information is not in paper, mark [NOT FOUND]
- English only"""
        
        method_prompt = f"""Describe the technical methodology in 40-50 sentences. Search through the entire paper for methodology-related content.

Title: {paper_title}
Content: {paper_text}

Describe what you find about:
- How the proposed method/algorithm works
- Mathematical formulation, if any
- Key components and their relationships
- Optimization or training approach
- Important parameters or settings
- Computational complexity, if mentioned
- Any theoretical analysis

Rules:
- Describe methodology-related content wherever it appears
- Extract exact numbers - no rounding
- If something is not described, mark [NOT DESCRIBED]
- Do not force sections that don't exist
- English only"""
        
        experiment_prompt = f"""Report evaluation and results from the entire paper in 40-50 sentences. Search for all experimental or validation content.

Title: {paper_title}
Content: {paper_text}

Report everything about:
- How the method was tested or evaluated
- Datasets or data used, with exact sizes
- Baseline methods compared against
- Metrics used to measure performance
- Numerical results and improvements
- Statistical significance if provided
- Ablation studies or component analysis
- Limitations or failure cases mentioned

Rules:
- Extract all exact numbers as written - preserve decimals
- If a value is not reported, mark [NOT REPORTED]
- Include qualifiers like "approximately" if in paper
- Focus on what IS evaluated, not what's missing
- English only"""
        
        try:
            # Generate Overview
            r1 = requests.post(
                self.url,
                json={"model": self.model, "prompt": overview_prompt, "stream": False},
                timeout=300,
            )
            overview = r1.json().get("response", "").strip()
            
            # Generate Method
            r2 = requests.post(
                self.url,
                json={"model": self.model, "prompt": method_prompt, "stream": False},
                timeout=300,
            )
            method = r2.json().get("response", "").strip()
            
            # Generate Experiments
            r3 = requests.post(
                self.url,
                json={"model": self.model, "prompt": experiment_prompt, "stream": False},
                timeout=300,
            )
            experiments = r3.json().get("response", "").strip()
            
            return {
                "overview": overview or "Failed to generate overview",
                "method": method or "Failed to generate method",
                "experiments": experiments or "Failed to generate experiments",
            }
        except Exception as e:
            error_msg = str(e)
            print(f"\n  ERROR in summarize_paper: {error_msg}\n")
            return {
                "overview": f"Error: {error_msg[:100]}",
                "method": f"Error: {error_msg[:100]}",
                "experiments": f"Error: {error_msg[:100]}",
            }

    def generate(self, title: str, abstract: str, context: str = None) -> str:
        """Generate summary from title and abstract (for conference paper search)"""
        if context:
            prompt = f"""Analyze the following paper and provide a comprehensive technical summary.

Title: {title}

Abstract:
{abstract}

Document Content:
{context}

Instructions:
- Provide a comprehensive summary that covers all key aspects
- Include problem statement, proposed methodology, experimental results, and conclusions
- Use specific technical terminology and metrics where applicable
- Focus on technical precision and accuracy
- Output must be in English only"""
        else:
            prompt = f"""Analyze the following paper and provide an accurate technical summary.

Title: {title}

Abstract:
{abstract}

Instructions:
- Summarize the main technical contributions and methodology
- Include key results and their significance
- Maintain scientific accuracy and precision
- Use domain-specific terminology
- Output must be in English only"""
        
        try:
            r = requests.post(
                self.url,
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=300,
            )
            response = r.json().get("response", "Summary generation failed").strip()
            return response if response else "Summary generation failed"
        except Exception as e:
            return f"Failed to generate summary: {str(e)[:50]}"
