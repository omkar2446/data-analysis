"""
AI Data Assistant - Complete System
Modules: File Processing, Data Extraction, Cleaning, Analysis, NLU, Visualization, Storage
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import re

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ==================== CORE COMPONENTS ====================

@dataclass
class ProcessedData:
    """Data class for holding processed data structures"""
    raw_data: Any
    structured_df: pd.DataFrame
    metadata: Dict = field(default_factory=dict)
    analysis_results: Dict = field(default_factory=dict)
    visualizations: Dict = field(default_factory=dict)

class FileProcessor(ABC):
    """Abstract base class for file processors"""
    
    @abstractmethod
    def process(self, file_path: str) -> ProcessedData:
        pass
    
    @staticmethod
    def get_processor(file_path: str) -> 'FileProcessor':
        """Factory method to get appropriate processor"""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.xlsx' or ext == '.xls':
            return ExcelProcessor()
        elif ext == '.pdf':
            return PDFProcessor()
        elif ext in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
            return ImageProcessor()
        else:
            raise ValueError(f"Unsupported file type: {ext}")

class ExcelProcessor(FileProcessor):
    """Process Excel files using pandas"""
    
    def process(self, file_path: str) -> ProcessedData:
        print(f"Processing Excel file: {file_path}")
        
        try:
            # Read Excel file
            xls = pd.ExcelFile(file_path)
            sheets_data = {}
            
            # Process each sheet
            for sheet_name in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet_name)
                sheets_data[sheet_name] = df
            
            # For simplicity, use first sheet or combine
            if sheets_data:
                main_df = list(sheets_data.values())[0]
            else:
                main_df = pd.DataFrame()
            
            return ProcessedData(
                raw_data=sheets_data,
                structured_df=main_df,
                metadata={
                    'file_type': 'excel',
                    'sheets': list(sheets_data.keys()),
                    'rows': len(main_df),
                    'columns': list(main_df.columns) if not main_df.empty else []
                }
            )
        except Exception as e:
            print(f"Error processing Excel file: {e}")
            return ProcessedData(raw_data=None, structured_df=pd.DataFrame())

class PDFProcessor(FileProcessor):
    """Process PDF files - Choose between PyMuPDF and pdfplumber"""
    
    def process(self, file_path: str) -> ProcessedData:
        print(f"Processing PDF file: {file_path}")
        
        try:
            # Try pdfplumber first
            import pdfplumber
            
            all_text = []
            tables = []
            
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    # Extract text
                    text = page.extract_text()
                    if text:
                        all_text.append(text)
                    
                    # Extract tables
                    page_tables = page.extract_tables()
                    for table in page_tables:
                        if table:
                            tables.append(table)
            
            # Convert tables to DataFrame if available
            if tables:
                # Use the first table with reasonable structure
                for table in tables:
                    if len(table) > 1 and len(table[0]) > 1:
                        df = pd.DataFrame(table[1:], columns=table[0])
                        break
                else:
                    # Create DataFrame from text if no tables found
                    df = self._text_to_dataframe(all_text)
            else:
                df = self._text_to_dataframe(all_text)
            
            return ProcessedData(
                raw_data={'text': all_text, 'tables': tables},
                structured_df=df,
                metadata={
                    'file_type': 'pdf',
                    'pages': len(all_text),
                    'tables_found': len(tables)
                }
            )
            
        except ImportError:
            print("pdfplumber not installed. Installing required packages...")
            # Fallback implementation
            return self._fallback_pdf_processing(file_path)
    
    def _text_to_dataframe(self, text_list: List[str]) -> pd.DataFrame:
        """Convert extracted text to structured DataFrame"""
        lines = []
        for text in text_list:
            lines.extend(text.split('\n'))
        
        # Simple heuristic: Look for tabular patterns
        data_lines = []
        for line in lines:
            # Split by common delimiters
            parts = re.split(r'\t|\s{2,}|,', line.strip())
            if len(parts) > 1:
                data_lines.append(parts)
        
        if len(data_lines) > 1:
            # Use first line as header if it looks like headers
            if all(len(str(x)) < 50 for x in data_lines[0]):
                df = pd.DataFrame(data_lines[1:], columns=data_lines[0])
            else:
                df = pd.DataFrame(data_lines)
        else:
            df = pd.DataFrame({'text': lines})
        
        return df
    
    def _fallback_pdf_processing(self, file_path: str) -> ProcessedData:
        """Fallback PDF processing without pdfplumber"""
        print("Using fallback PDF processing...")
        return ProcessedData(
            raw_data={'error': 'PDF processing requires pdfplumber'},
            structured_df=pd.DataFrame({'error': ['Install pdfplumber for PDF support']})
        )

class ImageProcessor(FileProcessor):
    """Process image files using OCR (Tesseract)"""
    
    def process(self, file_path: str) -> ProcessedData:
        print(f"Processing image file: {file_path}")
        
        try:
            import pytesseract
            from PIL import Image
            
            # Open image
            img = Image.open(file_path)
            
            # Perform OCR
            text = pytesseract.image_to_string(img)
            
            # Try to extract data
            df = self._ocr_to_dataframe(text)
            
            return ProcessedData(
                raw_data={'text': text, 'image': img},
                structured_df=df,
                metadata={
                    'file_type': 'image',
                    'ocr_text_length': len(text)
                }
            )
            
        except ImportError:
            print("Tesseract or PIL not installed.")
            return ProcessedData(
                raw_data={'error': 'OCR requires pytesseract and Pillow'},
                structured_df=pd.DataFrame({'error': ['Install pytesseract and Pillow for image support']})
            )
    
    def _ocr_to_dataframe(self, text: str) -> pd.DataFrame:
        """Convert OCR text to structured DataFrame"""
        lines = text.split('\n')
        data_lines = []
        
        for line in lines:
            line = line.strip()
            if line:
                # Try to split by common patterns
                parts = re.split(r'\t|\s{2,}|,', line)
                if len(parts) > 1:
                    data_lines.append(parts)
                else:
                    data_lines.append([line])
        
        if data_lines:
            # Check if first line could be headers
            if len(data_lines) > 1 and all(len(str(x)) < 30 for x in data_lines[0]):
                df = pd.DataFrame(data_lines[1:], columns=data_lines[0])
            else:
                df = pd.DataFrame(data_lines)
        else:
            df = pd.DataFrame()
        
        return df

class DataCleaner:
    """Clean and structure extracted data"""
    
    def __init__(self):
        self.detected_columns = []
        self.cleaning_log = []
    
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Main cleaning pipeline"""
        if df.empty:
            return df
        
        # Create a copy
        clean_df = df.copy()
        
        # 1. Clean column names
        clean_df = self._clean_column_names(clean_df)
        
        # 2. Detect and handle missing values
        clean_df = self._handle_missing_values(clean_df)
        
        # 3. Convert data types
        clean_df = self._convert_data_types(clean_df)
        
        # 4. Remove duplicates
        clean_df = self._remove_duplicates(clean_df)
        
        # 5. Reset index
        clean_df = clean_df.reset_index(drop=True)
        
        return clean_df
    
    def _clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names"""
        new_columns = []
        for col in df.columns:
            # Convert to string if not already
            col_str = str(col)
            
            # Remove special characters, extra spaces
            clean_col = re.sub(r'[^\w\s]', ' ', col_str)
            clean_col = re.sub(r'\s+', ' ', clean_col).strip()
            
            # Convert to snake_case
            clean_col = clean_col.lower().replace(' ', '_')
            
            # If empty after cleaning, use generic name
            if not clean_col:
                clean_col = f'column_{len(new_columns)}'
            
            new_columns.append(clean_col)
        
        df.columns = new_columns
        self.detected_columns = new_columns
        self.cleaning_log.append(f"Cleaned column names: {new_columns}")
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Intelligent missing value handling"""
        missing_report = {}
        
        for col in df.columns:
            # Count missing values
            missing_count = df[col].isnull().sum()
            
            if missing_count > 0:
                missing_report[col] = missing_count
                
                # Strategy based on column type
                if pd.api.types.is_numeric_dtype(df[col]):
                    # For numeric: fill with median
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    self.cleaning_log.append(f"Filled {missing_count} missing values in {col} with median: {median_val}")
                elif pd.api.types.is_string_dtype(df[col]):
                    # For strings: fill with mode or 'Unknown'
                    mode_val = df[col].mode()
                    fill_val = mode_val[0] if not mode_val.empty else 'Unknown'
                    df[col] = df[col].fillna(fill_val)
                    self.cleaning_log.append(f"Filled {missing_count} missing values in {col} with: {fill_val}")
                else:
                    # For other types: fill with forward fill
                    df[col] = df[col].ffill().bfill()
        
        if missing_report:
            print(f"Missing values handled: {missing_report}")
        
        return df
    
    def _convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Auto-detect and convert data types"""
        for col in df.columns:
            # Skip if all null
            if df[col].isnull().all():
                continue
            
            # Try to convert to numeric
            try:
                # Check if column contains numeric data
                numeric_series = pd.to_numeric(df[col], errors='coerce')
                non_null_numeric = numeric_series.dropna()
                
                if len(non_null_numeric) > len(df[col]) * 0.5:  # If >50% numeric
                    df[col] = numeric_series
                    self.cleaning_log.append(f"Converted {col} to numeric type")
                    
                    # Check if it's actually datetime (common in data)
                    if self._looks_like_date(df[col]):
                        try:
                            df[col] = pd.to_datetime(df[col])
                            self.cleaning_log.append(f"Converted {col} to datetime type")
                        except:
                            pass
            except:
                pass
            
            # Try to convert to datetime
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                try:
                    # Common date patterns
                    date_patterns = ['%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y', '%Y.%m.%d']
                    for pattern in date_patterns:
                        try:
                            temp = pd.to_datetime(df[col], format=pattern, errors='raise')
                            df[col] = temp
                            self.cleaning_log.append(f"Converted {col} to datetime with pattern {pattern}")
                            break
                        except:
                            continue
                except:
                    pass
        
        return df
    
    def _looks_like_date(self, series: pd.Series) -> bool:
        """Heuristic to check if numeric series might be dates"""
        # Check if values are in reasonable date ranges (e.g., 1900-2100)
        numeric_values = series.dropna()
        if len(numeric_values) == 0:
            return False
        
        # Check for typical Excel date numbers
        if numeric_values.mean() > 40000 and numeric_values.mean() < 50000:
            return True
        
        return False
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows"""
        initial_count = len(df)
        df = df.drop_duplicates()
        final_count = len(df)
        
        if initial_count != final_count:
            self.cleaning_log.append(f"Removed {initial_count - final_count} duplicate rows")
        
        return df

class AnalysisEngine:
    """Perform intelligent data analysis"""
    
    def __init__(self):
        self.insights = []
    
    def analyze(self, df: pd.DataFrame) -> Dict:
        """Comprehensive data analysis"""
        if df.empty:
            return {}
        
        analysis_results = {
            'basic_stats': self._basic_statistics(df),
            'trends': self._detect_trends(df),
            'comparisons': self._make_comparisons(df),
            'correlations': self._calculate_correlations(df),
            'anomalies': self._detect_anomalies(df),
            'patterns': self._find_patterns(df)
        }
        
        # Generate insights
        self._generate_insights(analysis_results, df)
        analysis_results['insights'] = self.insights
        
        return analysis_results
    
    def _basic_statistics(self, df: pd.DataFrame) -> Dict:
        """Calculate basic statistics"""
        stats = {}
        
        for col in df.select_dtypes(include=[np.number]).columns:
            stats[col] = {
                'mean': float(df[col].mean()),
                'median': float(df[col].median()),
                'std': float(df[col].std()),
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'sum': float(df[col].sum()),
                'count': int(df[col].count())
            }
        
        return stats
    
    def _detect_trends(self, df: pd.DataFrame) -> Dict:
        """Detect trends in time series data"""
        trends = {}
        date_cols = df.select_dtypes(include=['datetime64']).columns
        
        for date_col in date_cols:
            # Find numeric columns to analyze trends
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            for num_col in numeric_cols:
                if len(df) > 2:
                    # Simple linear trend detection
                    x = np.arange(len(df))
                    y = df[num_col].values
                    
                    # Handle NaN
                    mask = ~np.isnan(y)
                    if np.sum(mask) > 1:
                        coeffs = np.polyfit(x[mask], y[mask], 1)
                        slope = coeffs[0]
                        
                        trend_type = "increasing" if slope > 0 else "decreasing"
                        trends[f"{num_col}_over_{date_col}"] = {
                            'slope': float(slope),
                            'trend': trend_type,
                            'strength': 'strong' if abs(slope) > 0.1 else 'weak'
                        }
        
        return trends
    
    def _make_comparisons(self, df: pd.DataFrame) -> Dict:
        """Make intelligent comparisons"""
        comparisons = {}
        
        # Compare numeric columns
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
        
        if len(numeric_cols) >= 2:
            for i, col1 in enumerate(numeric_cols):
                for col2 in numeric_cols[i+1:]:
                    ratio = df[col1].mean() / df[col2].mean() if df[col2].mean() != 0 else 0
                    comparisons[f"{col1}_vs_{col2}"] = {
                        'ratio': float(ratio),
                        'larger': col1 if ratio > 1 else col2,
                        'difference': float(df[col1].mean() - df[col2].mean())
                    }
        
        # Find highest/lowest
        for col in numeric_cols:
            if not df[col].empty:
                max_val = df[col].max()
                min_val = df[col].min()
                max_idx = df[col].idxmax()
                min_idx = df[col].idxmin()
                
                comparisons[f"extreme_{col}"] = {
                    'highest': float(max_val),
                    'highest_index': int(max_idx) if pd.notnull(max_idx) else None,
                    'lowest': float(min_val),
                    'lowest_index': int(min_idx) if pd.notnull(min_idx) else None
                }
        
        return comparisons
    
    def _calculate_correlations(self, df: pd.DataFrame) -> Dict:
        """Calculate correlations between numeric columns"""
        correlations = {}
        
        numeric_df = df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) >= 2:
            corr_matrix = numeric_df.corr()
            
            # Find strong correlations
            strong_corr = []
            for i, col1 in enumerate(corr_matrix.columns):
                for j, col2 in enumerate(corr_matrix.columns[i+1:]):
                    corr_value = corr_matrix.iloc[i, i+j+1]
                    if abs(corr_value) > 0.7:  # Strong correlation threshold
                        strong_corr.append({
                            'columns': [col1, col2],
                            'correlation': float(corr_value),
                            'type': 'positive' if corr_value > 0 else 'negative'
                        })
            
            correlations['strong_correlations'] = strong_corr
            correlations['correlation_matrix'] = corr_matrix.to_dict()
        
        return correlations
    
    def _detect_anomalies(self, df: pd.DataFrame) -> Dict:
        """Detect anomalies in numeric data"""
        anomalies = {}
        
        for col in df.select_dtypes(include=[np.number]).columns:
            if len(df[col]) > 10:  # Need enough data
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                
                anomaly_indices = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index.tolist()
                
                if anomaly_indices:
                    anomalies[col] = {
                        'count': len(anomaly_indices),
                        'indices': anomaly_indices,
                        'values': df[col].iloc[anomaly_indices].tolist()
                    }
        
        return anomalies
    
    def _find_patterns(self, df: pd.DataFrame) -> Dict:
        """Find patterns in categorical data"""
        patterns = {}
        
        # For categorical columns
        cat_cols = df.select_dtypes(include=['object']).columns
        
        for col in cat_cols:
            value_counts = df[col].value_counts()
            if len(value_counts) > 0:
                patterns[col] = {
                    'most_common': value_counts.index[0] if not value_counts.empty else None,
                    'frequency': int(value_counts.iloc[0]) if not value_counts.empty else 0,
                    'unique_values': len(value_counts)
                }
        
        return patterns
    
    def _generate_insights(self, analysis_results: Dict, df: pd.DataFrame):
        """Generate natural language insights"""
        self.insights = []
        
        # Basic insight
        self.insights.append(f"Dataset contains {len(df)} rows and {len(df.columns)} columns.")
        
        # Insights from basic stats
        if 'basic_stats' in analysis_results:
            stats = analysis_results['basic_stats']
            for col, values in stats.items():
                self.insights.append(
                    f"{col}: Average = {values['mean']:.2f}, Range = {values['min']:.2f} to {values['max']:.2f}"
                )
        
        # Trend insights
        if 'trends' in analysis_results:
            for key, trend in analysis_results['trends'].items():
                self.insights.append(
                    f"Trend detected: {key} shows {trend['trend']} trend"
                )
        
        # Comparison insights
        if 'comparisons' in analysis_results:
            comps = analysis_results['comparisons']
            for key, comp in comps.items():
                if 'larger' in comp:
                    self.insights.append(f"{comp['larger']} is larger with ratio of {comp['ratio']:.2f}")

class VisualizationGenerator:
    """Generate visualizations from data"""
    
    def __init__(self):
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.style.use('seaborn-v0_8')
    
    def create_visualizations(self, df: pd.DataFrame, analysis_results: Dict) -> Dict:
        """Create various visualizations based on data"""
        vis_dict = {}
        
        if df.empty:
            return vis_dict
        
        # 1. Basic distribution plots for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols[:3]:  # Limit to first 3 numeric columns
            try:
                fig, ax = self.plt.subplots(figsize=(10, 6))
                df[col].hist(ax=ax, bins=20, edgecolor='black')
                ax.set_title(f'Distribution of {col}')
                ax.set_xlabel(col)
                ax.set_ylabel('Frequency')
                vis_dict[f'histogram_{col}'] = fig
            except:
                pass
        
        # 2. Time series plot if date column exists
        date_cols = df.select_dtypes(include=['datetime64']).columns
        if len(date_cols) > 0 and len(numeric_cols) > 0:
            date_col = date_cols[0]
            num_col = numeric_cols[0]
            
            try:
                fig, ax = self.plt.subplots(figsize=(12, 6))
                df.plot(x=date_col, y=num_col, ax=ax, marker='o', linewidth=2)
                ax.set_title(f'{num_col} over Time')
                ax.set_xlabel(date_col)
                ax.set_ylabel(num_col)
                ax.grid(True, alpha=0.3)
                ax.tick_params(axis='x', rotation=45)
                vis_dict['time_series'] = fig
            except:
                pass
        
        # 3. Correlation heatmap
        if len(numeric_cols) >= 2:
            try:
                corr_matrix = df[numeric_cols].corr()
                fig, ax = self.plt.subplots(figsize=(10, 8))
                im = ax.imshow(corr_matrix, cmap='coolwarm', aspect='auto')
                ax.set_xticks(range(len(numeric_cols)))
                ax.set_yticks(range(len(numeric_cols)))
                ax.set_xticklabels(numeric_cols, rotation=45, ha='right')
                ax.set_yticklabels(numeric_cols)
                ax.set_title('Correlation Heatmap')
                self.plt.colorbar(im, ax=ax)
                vis_dict['correlation_heatmap'] = fig
            except:
                pass
        
        # 4. Box plots for numeric columns
        if len(numeric_cols) > 0:
            try:
                fig, ax = self.plt.subplots(figsize=(10, 6))
                df[numeric_cols[:3]].boxplot(ax=ax)
                ax.set_title('Box Plot of Numeric Columns')
                ax.set_ylabel('Values')
                ax.tick_params(axis='x', rotation=45)
                vis_dict['box_plot'] = fig
            except:
                pass
        
        return vis_dict
    
    def save_visualizations(self, vis_dict: Dict, folder_path: str = 'visualizations'):
        """Save visualizations to files"""
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        saved_files = []
        for name, fig in vis_dict.items():
            file_path = os.path.join(folder_path, f'{name}.png')
            fig.savefig(file_path, bbox_inches='tight', dpi=100)
            self.plt.close(fig)
            saved_files.append(file_path)
        
        return saved_files

class NLUProcessor:
    """Natural Language Understanding for user queries"""
    
    def __init__(self):
        # Define patterns for different types of queries
        self.patterns = {
            'total': [
                r'total\s+(?:of\s+)?(\w+)',
                r'sum\s+(?:of\s+)?(\w+)',
                r'what is the total (\w+)',
                r'how much is the total (\w+)'
            ],
            'average': [
                r'average\s+(?:of\s+)?(\w+)',
                r'mean\s+(?:of\s+)?(\w+)',
                r'what is the average (\w+)'
            ],
            'maximum': [
                r'maximum\s+(?:of\s+)?(\w+)',
                r'highest\s+(?:of\s+)?(\w+)',
                r'what is the maximum (\w+)',
                r'which (\w+) has the highest (\w+)'
            ],
            'minimum': [
                r'minimum\s+(?:of\s+)?(\w+)',
                r'lowest\s+(?:of\s+)?(\w+)',
                r'what is the minimum (\w+)'
            ],
            'trend': [
                r'trend\s+(?:of\s+)?(\w+)',
                r'how is (\w+) changing',
                r'growth of (\w+)'
            ],
            'comparison': [
                r'compare (\w+) and (\w+)',
                r'(\w+) vs (\w+)',
                r'difference between (\w+) and (\w+)'
            ],
            'graph': [
                r'graph of (\w+)',
                r'chart of (\w+)',
                r'plot (\w+)',
                r'show (?:me\s+)?a graph of (\w+)'
            ],
            'summary': [
                r'summary',
                r'overview',
                r'what does the data show',
                r'key insights'
            ]
        }
        
    def parse_query(self, query: str, df_columns: List[str]) -> Dict:
        """Parse natural language query and extract intent"""
        query = query.lower().strip()
        
        # Check for each intent pattern
        for intent, patterns in self.patterns.items():
            for pattern in patterns:
                match = re.search(pattern, query)
                if match:
                    # Extract entities (column names mentioned)
                    entities = []
                    for group in match.groups():
                        if group:
                            # Find matching column
                            for col in df_columns:
                                if group in col.lower() or col.lower() in group:
                                    entities.append(col)
                                    break
                    
                    return {
                        'intent': intent,
                        'entities': entities,
                        'original_query': query
                    }
        
        # Default: return as unknown
        return {
            'intent': 'unknown',
            'entities': [],
            'original_query': query
        }

class AnswerGenerator:
    """Generate natural language answers from analysis"""
    
    def generate_answer(self, query_result: Dict, df: pd.DataFrame, 
                       analysis_results: Dict = None) -> str:
        """Generate answer based on parsed query"""
        intent = query_result.get('intent', 'unknown')
        entities = query_result.get('entities', [])
        
        if intent == 'total' and entities:
            col = entities[0]
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                total = df[col].sum()
                return f"The total {col} is {total:,.2f}"
        
        elif intent == 'average' and entities:
            col = entities[0]
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                avg = df[col].mean()
                return f"The average {col} is {avg:,.2f}"
        
        elif intent == 'maximum' and entities:
            col = entities[0]
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                max_val = df[col].max()
                idx = df[col].idxmax()
                return f"The maximum {col} is {max_val:,.2f} at row {idx}"
        
        elif intent == 'minimum' and entities:
            col = entities[0]
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                min_val = df[col].min()
                idx = df[col].idxmin()
                return f"The minimum {col} is {min_val:,.2f} at row {idx}"
        
        elif intent == 'summary':
            if analysis_results and 'insights' in analysis_results:
                insights = analysis_results['insights']
                response = "Here are the key insights:\n"
                for i, insight in enumerate(insights[:5], 1):
                    response += f"{i}. {insight}\n"
                return response
        
        elif intent == 'graph':
            return "I've generated visualizations for the data. You can find them in the 'visualizations' folder."
        
        return f"I understand you're asking about '{query_result.get('original_query', '')}'. " \
               f"Please try rephrasing or ask about specific columns: {list(df.columns)}"

class ReportGenerator:
    """Generate downloadable reports"""
    
    def generate_excel_report(self, df: pd.DataFrame, analysis_results: Dict, 
                             file_path: str = 'report.xlsx'):
        """Generate Excel report"""
        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            # Write cleaned data
            df.to_excel(writer, sheet_name='Cleaned Data', index=False)
            
            # Write analysis results
            if analysis_results:
                analysis_df = pd.DataFrame()
                for key, value in analysis_results.items():
                    if key == 'insights':
                        analysis_df[key] = value
                    elif isinstance(value, dict):
                        # Flatten nested dictionaries
                        for subkey, subvalue in value.items():
                            analysis_df[f"{key}_{subkey}"] = [str(subvalue)]
                
                if not analysis_df.empty:
                    analysis_df.to_excel(writer, sheet_name='Analysis', index=False)
        
        return file_path
    
    def generate_text_report(self, df: pd.DataFrame, analysis_results: Dict,
                           file_path: str = 'report.txt'):
        """Generate text report"""
        report_lines = []
        
        report_lines.append("=" * 60)
        report_lines.append("DATA ANALYSIS REPORT")
        report_lines.append("=" * 60)
        report_lines.append(f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Data summary
        report_lines.append("\n" + "=" * 60)
        report_lines.append("DATA SUMMARY")
        report_lines.append("=" * 60)
        report_lines.append(f"Rows: {len(df)}")
        report_lines.append(f"Columns: {len(df.columns)}")
        report_lines.append(f"Columns: {', '.join(df.columns.tolist())}")
        
        # Analysis results
        if analysis_results:
            report_lines.append("\n" + "=" * 60)
            report_lines.append("ANALYSIS RESULTS")
            report_lines.append("=" * 60)
            
            if 'insights' in analysis_results:
                report_lines.append("\nKEY INSIGHTS:")
                for insight in analysis_results['insights']:
                    report_lines.append(f"  • {insight}")
            
            if 'trends' in analysis_results:
                report_lines.append("\nTRENDS DETECTED:")
                for trend_key, trend_info in analysis_results['trends'].items():
                    report_lines.append(f"  • {trend_key}: {trend_info.get('trend', '')}")
        
        # Write to file
        with open(file_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        return file_path

class StorageManager:
    """Manage data storage (local or cloud)"""
    
    def __init__(self, use_cloud: bool = False, config: Dict = None):
        self.use_cloud = use_cloud
        self.config = config or {}
        
        if use_cloud:
            self._init_cloud_storage()
    
    def _init_cloud_storage(self):
        """Initialize cloud storage connection"""
        # Placeholder for Supabase/Firebase initialization
        # In production, implement actual connection
        print("Cloud storage initialized (placeholder)")
    
    def save_data(self, user_id: str, data_id: str, data: ProcessedData, 
                 metadata: Dict = None):
        """Save processed data"""
        if self.use_cloud:
            return self._save_to_cloud(user_id, data_id, data, metadata)
        else:
            return self._save_locally(user_id, data_id, data, metadata)
    
    def _save_locally(self, user_id: str, data_id: str, data: ProcessedData,
                     metadata: Dict = None):
        """Save data locally"""
        # Create user directory
        user_dir = f"user_data/{user_id}"
        os.makedirs(user_dir, exist_ok=True)
        
        # Save data
        data_file = f"{user_dir}/{data_id}.pkl"
        try:
            data.structured_df.to_pickle(data_file)
            
            # Save metadata
            meta_file = f"{user_dir}/{data_id}_meta.json"
            meta_data = {
                'user_id': user_id,
                'data_id': data_id,
                'timestamp': datetime.now().isoformat(),
                'metadata': metadata or {},
                'columns': list(data.structured_df.columns),
                'shape': data.structured_df.shape
            }
            with open(meta_file, 'w') as f:
                json.dump(meta_data, f, indent=2)
            
            return True
        except Exception as e:
            print(f"Error saving data locally: {e}")
            return False
    
    def _save_to_cloud(self, user_id: str, data_id: str, data: ProcessedData,
                      metadata: Dict = None):
        """Save data to cloud (placeholder)"""
        print(f"Would save to cloud: {user_id}/{data_id}")
        # Implement actual cloud storage here
        return True
    
    def load_data(self, user_id: str, data_id: str) -> Optional[ProcessedData]:
        """Load processed data"""
        if self.use_cloud:
            return self._load_from_cloud(user_id, data_id)
        else:
            return self._load_locally(user_id, data_id)
    
    def _load_locally(self, user_id: str, data_id: str) -> Optional[ProcessedData]:
        """Load data from local storage"""
        data_file = f"user_data/{user_id}/{data_id}.pkl"
        meta_file = f"user_data/{user_id}/{data_id}_meta.json"
        
        if os.path.exists(data_file):
            try:
                df = pd.read_pickle(data_file)
                return ProcessedData(
                    raw_data=None,
                    structured_df=df,
                    metadata={'loaded_from': data_file}
                )
            except:
                pass
        
        return None

class AIAssistant:
    """Main AI Assistant Class"""

    def __init__(self, user_id: str = "default_user", use_cloud_storage: bool = False):
        self.user_id = user_id
        self.processed_data = None
        self.analysis_results = {}
        self.visualizations = {}

        # Core modules
        self.cleaner = DataCleaner()
        self.analyzer = AnalysisEngine()
        self.visualizer = VisualizationGenerator()
        self.nlu = NLUProcessor()
        self.answer_gen = AnswerGenerator()
        self.report_gen = ReportGenerator()
        self.storage = StorageManager(use_cloud=use_cloud_storage)

        print(f"✅ AI Assistant initialized for user: {user_id}")

    # ====================================================
    # FILE PROCESSING
    # ====================================================
    def process_file(self, file_path: str) -> bool:
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return False

        try:
            processor = FileProcessor.get_processor(file_path)
            processed_data = processor.process(file_path)

            # Clean
            cleaned_df = self.cleaner.clean(processed_data.structured_df)
            processed_data.structured_df = cleaned_df

            # Analyze
            self.analysis_results = self.analyzer.analyze(cleaned_df)
            processed_data.analysis_results = self.analysis_results

            # Visuals
            self.visualizations = self.visualizer.create_visualizations(
                cleaned_df, self.analysis_results
            )
            processed_data.visualizations = self.visualizations

            # Save
            data_id = f"data_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.storage.save_data(
                self.user_id,
                data_id,
                processed_data,
                {"source": file_path}
            )

            self.processed_data = processed_data

            print("\n✅ PROCESSING COMPLETE")
            print(f"Rows: {len(cleaned_df)} | Columns: {len(cleaned_df.columns)}")
            print("Columns:", list(cleaned_df.columns))

            return True

        except Exception as e:
            print("❌ Error:", e)
            return False

    # ====================================================
    # QUESTION ANSWERING (FIXED)
    # ====================================================
    def ask_question(self, question: str) -> str:
        if self.processed_data is None:
            return "❌ No data loaded. Please process a file first."

        df = self.processed_data.structured_df
        question = question.strip().lower()

        # ✅ SINGLE WORD SUPPORT (sales, profit, etc.)
        if len(question.split()) == 1:
            if question in df.columns:
                stats = self.analysis_results.get("basic_stats", {}).get(question, {})
                return (
                    f"📊 Summary for '{question}':\n"
                    f"• Total: {stats.get('sum', 'N/A')}\n"
                    f"• Average: {stats.get('mean', 'N/A')}\n"
                    f"• Min: {stats.get('min', 'N/A')}\n"
                    f"• Max: {stats.get('max', 'N/A')}"
                )
            else:
                return f"❌ Column '{question}' not found.\nAvailable columns: {list(df.columns)}"

        # NLP-based question
        parsed = self.nlu.parse_query(question, df.columns.tolist())
        return self.answer_gen.generate_answer(parsed, df, self.analysis_results)

    # ====================================================
    # REPORTS
    # ====================================================
    def generate_report(self, report_type="excel"):
        if self.processed_data is None:
            return "❌ No data available."

        df = self.processed_data.structured_df

        if report_type == "excel":
            return self.report_gen.generate_excel_report(df, self.analysis_results)
        elif report_type == "text":
            return self.report_gen.generate_text_report(df, self.analysis_results)
        else:
            return "❌ Unsupported report type"

    # ====================================================
    # DASHBOARD
    # ====================================================
    def show_dashboard(self):
        if self.processed_data is None:
            print("❌ No data loaded.")
            return

        df = self.processed_data.structured_df

        print("\n📊 DATA DASHBOARD")
        print("=" * 50)
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        print("\nColumn Summary:")
        for col in df.columns:
            print(f"• {col} ({df[col].dtype})")

        print("\n📈 Statistics:")
        for col in df.select_dtypes(include=[np.number]).columns:
            print(
                f"{col} → Mean: {df[col].mean():.2f}, "
                f"Min: {df[col].min():.2f}, "
                f"Max: {df[col].max():.2f}"
            )

    # ====================================================
    # PREVIEW
    # ====================================================
    def get_data_preview(self, n_rows=5):
        if self.processed_data:
            return self.processed_data.structured_df.head(n_rows)
        return None


# ==================== USAGE EXAMPLE ====================

def main():
    assistant = AIAssistant(user_id="user_123")

    print("📂 Please provide a file path to analyze:")
    file_path = input("Enter file path: ").strip()

    if not file_path:
        print("❌ No file provided. Exiting.")
        return

    success = assistant.process_file(file_path)

    if not success:
        print("❌ Failed to process file.")
        return

    while True:
        print("\nAsk a question (or type 'exit'):")
        query = input(">> ")

        if query.lower() == "exit":
            break

        answer = assistant.ask_question(query)
        print("🤖", answer)
    
    # 
    
    # Generate reports
    print("\n" + "="*60)
    print("Generating Reports...")
    print("="*60)
    
    excel_report = assistant.generate_report('excel')
    print(excel_report)
    
    text_report = assistant.generate_report('text')
    print(text_report)
    
    # Show dashboard
    print("\n" + "="*60)
    print("Data Dashboard")
    print("="*60)
    assistant.show_dashboard()
    
    print("\n✅ AI Assistant Demo Complete!")

if __name__ == "__main__":
    main()