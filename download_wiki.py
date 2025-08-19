#!/usr/bin/env python3
"""
Vintage Story Wiki Data Acquisition and Processing

This module handles downloading the complete Vintage Story Wiki XML dump,
cleaning the content, and converting it to structured JSONL format for
ingestion into the RAG system.
"""

import os
import json
import requests
import xml.etree.ElementTree as ET
from urllib.parse import urljoin, urlparse
from pathlib import Path
from typing import Dict, List, Optional, Generator
import re
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VintageStoryWikiProcessor:
    """Handles Vintage Story wiki data acquisition and processing."""
    
    def __init__(self, data_dir: str = "wiki_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Vintage Story wiki configuration
        self.wiki_base_url = "https://wiki.vintagestory.at"
        self.wiki_api_url = f"{self.wiki_base_url}/api.php"
        self.xml_dump_path = self.data_dir / "vs_wiki_dump.xml"
        self.jsonl_output_path = self.data_dir / "vs_wiki_articles.jsonl"
        
        # Article filtering configuration
        self.min_article_length = 100  # Filter out stubs under 100 characters
        
    def download_wiki_dump(self) -> bool:
        """
        Download the complete Vintage Story Wiki XML dump.
        
        Returns:
            bool: True if download successful, False otherwise
        """
        try:
            logger.info("Starting Vintage Story wiki dump download...")
            
            # Get the export URL for all pages
            export_params = {
                'action': 'query',
                'format': 'json',
                'generator': 'allpages',
                'gaplimit': 'max',
                'gapfilterredir': 'nonredirects',
                'prop': 'revisions',
                'rvprop': 'content|timestamp',
                'rvslots': 'main'
            }
            
            all_articles = []
            continue_token = None
            
            while True:
                params = export_params.copy()
                if continue_token:
                    params.update(continue_token)
                
                logger.info(f"Fetching batch of articles...")
                response = requests.get(self.wiki_api_url, params=params, timeout=30)
                response.raise_for_status()
                
                data = response.json()
                
                if 'query' in data and 'pages' in data['query']:
                    pages = data['query']['pages']
                    all_articles.extend(pages.values())
                    logger.info(f"Downloaded {len(pages)} articles in this batch")
                
                # Check for continuation
                if 'continue' in data:
                    continue_token = data['continue']
                else:
                    break
            
            logger.info(f"Downloaded {len(all_articles)} total articles")
            
            # Save as XML-like structure for processing
            self._save_articles_as_xml(all_articles)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to download wiki dump: {e}")
            return False
    
    def _save_articles_as_xml(self, articles: List[Dict]) -> None:
        """Save articles in XML format for consistent processing."""
        root = ET.Element("mediawiki")
        
        for article in articles:
            if 'revisions' not in article or not article['revisions']:
                continue
                
            page_elem = ET.SubElement(root, "page")
            
            # Add page metadata
            title_elem = ET.SubElement(page_elem, "title")
            title_elem.text = article.get('title', '')
            
            id_elem = ET.SubElement(page_elem, "id")
            id_elem.text = str(article.get('pageid', ''))
            
            # Add revision content
            revision = article['revisions'][0]
            revision_elem = ET.SubElement(page_elem, "revision")
            
            text_elem = ET.SubElement(revision_elem, "text")
            if 'slots' in revision and 'main' in revision['slots']:
                text_elem.text = revision['slots']['main'].get('*', '')
            else:
                text_elem.text = revision.get('*', '')
        
        # Write XML to file
        tree = ET.ElementTree(root)
        tree.write(self.xml_dump_path, encoding='utf-8', xml_declaration=True)
        logger.info(f"Saved XML dump to {self.xml_dump_path}")
    
    def clean_wiki_text(self, raw_text: str) -> str:
        """
        Clean wiki markup and templates from raw article text.
        
        Args:
            raw_text: Raw wiki markup text
            
        Returns:
            str: Cleaned plain text content
        """
        if not raw_text:
            return ""
        
        text = raw_text
        
        # Remove wiki templates ({{...}})
        # Handle nested templates by counting braces
        while '{{' in text:
            start = text.find('{{')
            if start == -1:
                break
            
            brace_count = 0
            pos = start
            while pos < len(text):
                if text[pos:pos+2] == '{{':
                    brace_count += 1
                    pos += 2
                elif text[pos:pos+2] == '}}':
                    brace_count -= 1
                    pos += 2
                    if brace_count == 0:
                        text = text[:start] + text[pos:]
                        break
                else:
                    pos += 1
            else:
                # No closing braces found, remove from start position
                text = text[:start]
                break
        
        # Remove wiki links but keep the display text
        # [[Link|Display]] -> Display
        # [[Link]] -> Link
        text = re.sub(r'\[\[([^|\]]+)\|([^\]]+)\]\]', r'\2', text)
        text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
        
        # Remove external links but keep display text
        # [http://example.com Display] -> Display
        text = re.sub(r'\[https?://[^\s\]]+\s+([^\]]+)\]', r'\1', text)
        text = re.sub(r'\[https?://[^\s\]]+\]', '', text)
        
        # Remove file/image references
        text = re.sub(r'\[\[File:[^\]]+\]\]', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\[\[Image:[^\]]+\]\]', '', text, flags=re.IGNORECASE)
        
        # Remove categories
        text = re.sub(r'\[\[Category:[^\]]+\]\]', '', text, flags=re.IGNORECASE)
        
        # Remove remaining category references
        text = re.sub(r'^Category:[^\n]*$', '', text, flags=re.MULTILINE)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove wiki formatting
        text = re.sub(r"'''([^']+)'''", r'\1', text)  # Bold
        text = re.sub(r"''([^']+)''", r'\1', text)    # Italic
        
        # Remove section headers
        text = re.sub(r'^=+\s*(.+?)\s*=+$', r'\1', text, flags=re.MULTILINE)
        
        # Remove table markup
        text = re.sub(r'^\{\|.*?\|\}$', '', text, flags=re.MULTILINE | re.DOTALL)
        text = re.sub(r'^\|-.*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\|.*$', '', text, flags=re.MULTILINE)
        
        # Remove references and citations
        text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'<ref[^>]*/?>', '', text, flags=re.IGNORECASE)
        
        # Remove remaining reference text
        text = re.sub(r'This is a reference', '', text)
        
        # Clean up whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Multiple newlines to double
        text = re.sub(r'[ \t]+', ' ', text)      # Multiple spaces to single
        text = text.strip()
        
        return text
    
    def process_dump_to_jsonl(self) -> bool:
        """
        Process the XML dump and convert to JSONL format with metadata preservation.
        
        Returns:
            bool: True if processing successful, False otherwise
        """
        try:
            if not self.xml_dump_path.exists():
                logger.error(f"XML dump not found at {self.xml_dump_path}")
                return False
            
            logger.info("Processing XML dump to JSONL format...")
            
            # Parse XML dump
            tree = ET.parse(self.xml_dump_path)
            root = tree.getroot()
            
            articles_processed = 0
            articles_filtered = 0
            
            with open(self.jsonl_output_path, 'w', encoding='utf-8') as f:
                for page in tqdm(root.findall('page'), desc="Processing articles"):
                    article_data = self._process_article(page)
                    
                    if article_data:
                        # Apply filtering logic
                        if len(article_data['text']) >= self.min_article_length:
                            f.write(json.dumps(article_data, ensure_ascii=False) + '\n')
                            articles_processed += 1
                        else:
                            articles_filtered += 1
            
            logger.info(f"Processed {articles_processed} articles")
            logger.info(f"Filtered out {articles_filtered} stub articles (< {self.min_article_length} chars)")
            logger.info(f"JSONL output saved to {self.jsonl_output_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to process XML dump: {e}")
            return False
    
    def _process_article(self, page_elem: ET.Element) -> Optional[Dict]:
        """
        Process a single article from XML and extract metadata.
        
        Args:
            page_elem: XML element representing a wiki page
            
        Returns:
            Dict: Article data with metadata, or None if invalid
        """
        try:
            # Extract title
            title_elem = page_elem.find('title')
            if title_elem is None or not title_elem.text:
                return None
            
            title = title_elem.text.strip()
            
            # Skip redirect pages and special pages
            if title.startswith(('User:', 'Talk:', 'File:', 'Template:', 'Category:', 'Special:')):
                return None
            
            # Extract page ID
            id_elem = page_elem.find('id')
            page_id = id_elem.text if id_elem is not None else ""
            
            # Extract content from revision
            revision = page_elem.find('revision')
            if revision is None:
                return None
            
            text_elem = revision.find('text')
            if text_elem is None or not text_elem.text:
                return None
            
            raw_text = text_elem.text
            
            # Clean the text
            cleaned_text = self.clean_wiki_text(raw_text)
            
            if not cleaned_text.strip():
                return None
            
            # Construct article URL
            # Convert title to URL format (spaces to underscores, URL encoding)
            url_title = title.replace(' ', '_')
            article_url = f"{self.wiki_base_url}/wiki/{url_title}"
            
            return {
                'title': title,
                'text': cleaned_text,
                'url': article_url,
                'source': 'vintage_story_wiki',
                'page_id': page_id
            }
            
        except Exception as e:
            logger.warning(f"Failed to process article: {e}")
            return None
    
    def get_articles(self) -> Generator[Dict, None, None]:
        """
        Generator that yields processed articles from the JSONL file.
        
        Yields:
            Dict: Article data with metadata
        """
        if not self.jsonl_output_path.exists():
            logger.error(f"JSONL file not found at {self.jsonl_output_path}")
            return
        
        with open(self.jsonl_output_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse JSON line: {e}")
    
    def get_article_count(self) -> int:
        """
        Get the total number of processed articles.
        
        Returns:
            int: Number of articles in the JSONL file
        """
        if not self.jsonl_output_path.exists():
            return 0
        
        count = 0
        with open(self.jsonl_output_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    count += 1
        return count
    
    def run_full_pipeline(self) -> bool:
        """
        Run the complete wiki processing pipeline.
        
        Returns:
            bool: True if entire pipeline successful, False otherwise
        """
        logger.info("Starting complete Vintage Story wiki processing pipeline...")
        
        # Step 1: Download wiki dump
        if not self.download_wiki_dump():
            logger.error("Failed to download wiki dump")
            return False
        
        # Step 2: Process to JSONL
        if not self.process_dump_to_jsonl():
            logger.error("Failed to process wiki dump to JSONL")
            return False
        
        # Step 3: Report results
        article_count = self.get_article_count()
        logger.info(f"Pipeline complete! Processed {article_count} articles")
        logger.info(f"Articles saved to: {self.jsonl_output_path}")
        
        return True


def main():
    """Main entry point for wiki processing."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Download and process Vintage Story wiki")
    parser.add_argument("--data-dir", default="wiki_data", 
                       help="Directory to store wiki data (default: wiki_data)")
    parser.add_argument("--download-only", action="store_true",
                       help="Only download the wiki dump, don't process")
    parser.add_argument("--process-only", action="store_true", 
                       help="Only process existing dump, don't download")
    
    args = parser.parse_args()
    
    processor = VintageStoryWikiProcessor(data_dir=args.data_dir)
    
    if args.download_only:
        success = processor.download_wiki_dump()
    elif args.process_only:
        success = processor.process_dump_to_jsonl()
    else:
        success = processor.run_full_pipeline()
    
    if success:
        print("✅ Wiki processing completed successfully!")
        article_count = processor.get_article_count()
        print(f"📄 Total articles processed: {article_count}")
        print(f"💾 Output file: {processor.jsonl_output_path}")
    else:
        print("❌ Wiki processing failed!")
        exit(1)


if __name__ == "__main__":
    main()