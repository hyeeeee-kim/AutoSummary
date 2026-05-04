"""PDF processing - extract text from PDF files and generate summaries"""
from pathlib import Path
from typing import List, Dict, Tuple
import pdfplumber
import re
from tqdm import tqdm
from datetime import datetime


class PDFExtractor:
    """Extract text from PDF files"""
    
    @staticmethod
    def extract_text(pdf_path: str, max_pages: int = 50) -> str:
        """Extract text from PDF file
        
        Args:
            pdf_path: Path to PDF file
            max_pages: Maximum pages to extract (for performance)
        
        Returns:
            Extracted text content
        """
        try:
            with pdfplumber.open(pdf_path) as pdf:
                text = ""
                page_limit = min(len(pdf.pages), max_pages)
                
                for page in pdf.pages[:page_limit]:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                return text.strip()
        except Exception as e:
            print(f"  ERROR reading {pdf_path}: {str(e)}")
            return ""


class TextCleaner:
    """Clean and normalize extracted PDF text for academic papers"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean PDF text by removing noise and normalizing formatting
        
        Args:
            text: Raw extracted text
        
        Returns:
            Cleaned text optimized for LLM processing
        """
        # Remove control characters
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
        
        # Remove page numbers (various formats)
        text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)  # Standalone numbers
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)  # Numbers between lines
        
        # Remove common headers/footers
        text = re.sub(r'(?:^|\n)(?:arXiv|doi|http\S+).*?(?:\n|$)', '', text, flags=re.MULTILINE)
        
        # Fix hyphenated words split across lines
        text = re.sub(r'(\w+)-\n\s*', r'\1', text)  # e.g., "distribut-\ned" -> "distributed"
        
        # Normalize whitespace intelligently
        text = re.sub(r'\n{3,}', '\n\n', text)  # Multiple blank lines to double newline
        text = re.sub(r' {2,}', ' ', text)  # Multiple spaces to single space
        text = re.sub(r'\n\s+', '\n', text)  # Leading whitespace on lines
        
        # Preserve mathematical notation - convert common LaTeX to readable form
        text = re.sub(r'\$\$', '\n', text)  # Display math markers
        text = re.sub(r'\\cite\{([^}]+)\}', r'[\1]', text)  # LaTeX citations
        
        # Remove references section and beyond (often noisy)
        references_match = re.search(r'\b(?:REFERENCES|References|Bibliography|BIBLIOGRAPHY)\b', text)
        if references_match:
            text = text[:references_match.start()]
        
        return text.strip()
    
    @staticmethod
    def extract_sections(text: str) -> Dict[str, str]:
        """Extract major sections from academic paper text
        
        Args:
            text: Cleaned paper text
        
        Returns:
            Dictionary with section names as keys and text as values
        """
        sections = {}
        
        # English section patterns with priority order
        # Patterns optimized for academic papers
        section_patterns = {
            'abstract': r'\b(?:ABSTRACT|Abstract)\b\s*(?:\n|:)',
            'introduction': r'\b(?:INTRODUCTION|Introduction|1\.\s+Introduction|1\s+INTRODUCTION)\b\s*(?:\n|:)',
            'related_work': r'\b(?:RELATED\s+WORK|Related\s+Work|Background|BACKGROUND|2\.\s+Related\s+Work)\b\s*(?:\n|:)',
            'method': r'\b(?:METHOD(?:OLOGY)?|Method(?:ology)?|APPROACH|Approach|PROPOSED\s+(?:METHOD|APPROACH)|Proposed|3\.\s+(?:Method|Methodology|Approach))\b\s*(?:\n|:)',
            'experiments': r'\b(?:EXPERIMENT(?:S)?|Experiment(?:s)?|EVALUATION|Evaluation|EXPERIMENTAL\s+SETUP|4\.\s+Experiment)\b\s*(?:\n|:)',
            'results': r'\b(?:RESULTS?|Result(?:s)?|FINDINGS?|Finding(?:s)?|4\.\s+Result)\b\s*(?:\n|:)',
            'conclusion': r'\b(?:CONCLUSION(?:S)?|Conclusion(?:s)?|DISCUSSION|Discussion|5\.\s+Conclusion|6\.\s+Conclusion)\b\s*(?:\n|:)',
        }
        
        # Find section positions
        positions = {}
        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text)
            if match:
                positions[section_name] = match.start()
        
        if not positions:
            # If no sections found, return full text as 'content'
            return {'content': text}
        
        # Sort by position and extract sections
        sorted_sections = sorted(positions.items(), key=lambda x: x[1])
        
        for i, (section_name, start_pos) in enumerate(sorted_sections):
            # End position is the start of next section (or end of text)
            if i < len(sorted_sections) - 1:
                end_pos = sorted_sections[i + 1][1]
            else:
                end_pos = len(text)
            
            section_text = text[start_pos:end_pos].strip()
            
            # Remove section header line(s)
            section_text = re.sub(r'^[^\n]*(?:ABSTRACT|Abstract|Introduction|Method|Results?|Experiments?|Conclusion)[^\n]*\n+', '', section_text, flags=re.IGNORECASE)
            section_text = section_text.strip()
            
            # Only keep sections with meaningful content
            if len(section_text) > 100:
                sections[section_name] = section_text
        
        return sections


class PDFSummaryProcessor:
    """Process PDFs from a directory and generate summaries with streaming output"""
    
    def __init__(self, summary_generator):
        """Initialize with a summary generator
        
        Args:
            summary_generator: SummaryGenerator instance from summarizer module
        """
        self.summary_generator = summary_generator
        self.extractor = PDFExtractor()
        self.cleaner = TextCleaner()
    
    def find_pdfs(self, directory: str) -> List[Path]:
        """Find all PDF files in directory
        
        Args:
            directory: Directory path to search
        
        Returns:
            List of PDF file paths
        """
        dir_path = Path(directory)
        
        if not dir_path.exists():
            return []
        
        if not dir_path.is_dir():
            return []
        
        # Find all PDF files recursively
        pdfs = list(dir_path.glob("**/*.pdf"))
        return sorted(pdfs)
    
    @staticmethod
    def extract_title_from_text(text: str) -> str:
        """Extract paper title from text (first meaningful line)"""
        lines = text.split('\n')
        
        for line in lines[:20]:  # Check first 20 lines
            line = line.strip()
            
            # Skip empty, very short, or section headers
            if not line or len(line) < 15 or len(line) > 300:
                continue
            
            # Skip lines that look like section headers or body text
            if any(pattern in line for pattern in [
                'Abstract', 'Introduction', 'Method', 'Experiment', 
                'Result', 'Conclusion', 'Reference', 'Acknowledgment',
                'arXiv', 'doi:', 'http', 'email', '@',
                'we propose', 'in this paper', 'this work', 
                'the paper', 'our method', 'our approach'
            ]):
                continue
            
            # Check if it looks like a title (multiple capitalized words or proper nouns)
            capital_ratio = sum(1 for c in line if c.isupper()) / len(line)
            word_count = len(line.split())
            
            # Title candidates: reasonable capital ratio, 3-20 words
            if capital_ratio > 0.15 and 3 <= word_count <= 20:
                return line
        
        return ""
    
    def _prepare_full_text(self, sections: Dict[str, str], title_from_file: str = "") -> Tuple[str, str]:
        """Prepare full text from sections for LLM with improved organization
        
        Args:
            sections: Dictionary of extracted sections
            title_from_file: Extracted title from filename as fallback
        
        Returns:
            Tuple of (full_text, extracted_title)
        """
        # Priority order for sections: abstract first, then method/experiments, then others
        priority_sections = [
            'abstract',
            'introduction', 
            'related_work',
            'method',
            'experiments',
            'results',
            'conclusion',
            'content'
        ]
        
        text_parts = []
        for section in priority_sections:
            if section in sections and sections[section]:
                # Preserve section length more - LLM benefits from more context
                # But cap extremely long sections
                section_text = sections[section]
                if len(section_text) > 8000:
                    # For very long sections, keep first and last parts
                    section_text = section_text[:6000] + "\n\n[...middle section truncated...]\n\n" + section_text[-2000:]
                text_parts.append(section_text)
        
        full_text = "\n\n".join(text_parts) if text_parts else sections.get('content', '')
        
        # Extract title from content if possible
        extracted_title = self.extract_title_from_text(full_text)
        if not extracted_title:
            extracted_title = title_from_file
        
        return full_text, extracted_title
    
    def process_directory_streaming(self, directory: str, output_file: Path) -> int:
        """Process all PDFs and write to markdown file in streaming fashion
        
        Args:
            directory: Directory path containing PDF files
            output_file: Path to output markdown file
        
        Returns:
            Count of successfully processed papers
        """
        pdfs = self.find_pdfs(directory)
        
        if not pdfs:
            print(f"  WARNING: No PDF files found in {directory}\n")
            return 0
        
        print(f"\n  Found: {len(pdfs)} PDF files\n")
        
        count = 0
        
        # Write header to file
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"# Paper Summary - Papers\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Papers: {len(pdfs)}\n\n")
        
        # Process each PDF and append to file
        for i, pdf_path in enumerate(tqdm(pdfs, desc="  Processing PDFs"), 1):
            # Extract text
            text = self.extractor.extract_text(str(pdf_path), max_pages=50)
            
            if not text:
                continue
            
            # Clean text aggressively for LLM readability
            text = self.cleaner.clean_text(text)
            
            if not text or len(text) < 200:
                continue
            
            # Extract sections
            sections = self.cleaner.extract_sections(text)
            
            # Prepare full text and extract title
            title_from_file = pdf_path.stem.replace("_", " ")
            full_text, extracted_title = self._prepare_full_text(sections, title_from_file)
            
            # Prefer extracted title, but validate it
            # If extracted title looks suspicious (too long, contains fragments), use filename
            if extracted_title and len(extracted_title) < 200:
                final_title = extracted_title
            else:
                final_title = title_from_file
            
            # Generate summary
            try:
                summary = self.summary_generator.summarize_paper(full_text, final_title)
                
                # Write to file
                with open(output_file, "a", encoding="utf-8") as f:
                    f.write(f"## {i}. {final_title}\n\n")
                    
                    if summary.get("overview"):
                        f.write(f"**Overview**:\n")
                        f.write(f"{summary['overview']}\n\n")
                    
                    if summary.get("method"):
                        f.write(f"**Method**:\n")
                        f.write(f"{summary['method']}\n\n")
                    
                    if summary.get("experiments"):
                        f.write(f"**Experiments**:\n")
                        f.write(f"{summary['experiments']}\n\n")
                    
                    f.write(f"---\n\n")
                
                count += 1
            except Exception as e:
                print(f"  Error summarizing {pdf_path.name}: {str(e)}")
                continue
        
        return count
