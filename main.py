import os
import uvicorn
import uuid
from typing import Dict, List, Optional, Any
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
# from vsyfinal import NLPVisualizer
import io
import json
import traceback
import numpy as np
from chat_japan import OpenAIChatModule

api_key = "ea"
base_url = "h"
chat_module = OpenAIChatModule(api_key, base_url)
# visualizer = NLPVisualizer(chat_module)
# Pandas creates special number types (np.int64, np.float64)
#Regular JSON can't handle these types
class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.dtype):
            return str(obj)
        return super().default(obj)
# for supporting japanese text
class CustomJSONResponse(JSONResponse):
    def render(self, content):
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            indent=None,
            separators=(",", ":"),
            cls=NumpyJSONEncoder,
        ).encode("utf-8")
    
# class VisualizationRequest(BaseModel):
#     prompt: str
#     session_id: str

class DataAnalyzer:
    def __init__(self, chat_module=None):
        self.df = None
        self.file_path = None
        self.file_type = None
        self.excel_file = None  
        self.sheet_names = [] 
        self.chat_history = []
        self.chat_module = chat_module
        self.column_mappings = {
            'product': ['product', 'product_id', 'product_name', 'item', 'item_id'],
            'sell': ['sell', 'sales', 'revenue', 'sold', 'quantity_sold'],
            'price': ['price', 'unit_price', 'selling_price', 'cost'],
            'quantity': ['quantity', 'qty', 'amount', 'units'],
            'date': ['date', 'sale_date', 'transaction_date', 'order_date'],
            'customer': ['customer', 'customer_id', 'client', 'buyer'],
            'category': ['category', 'type', 'segment', 'department']
        }
        self.analysis_templates = {
            "Sales Analysis": "Show me the total sales by product category over time",
            "Customer Insights": "Who are our top 10 customers by revenue?",
            "Trend Analysis": "What's the month-over-month growth trend in sales?",
            "Product Performance": "Which products have the highest profit margins?",
            "Inventory Analysis": "Show me products with low stock levels",
        }

# column name matching function
    def get_matching_column(self, semantic_term):
        try:
            semantic_term = semantic_term.lower()
            for category, possibilities in self.column_mappings.items():
                if semantic_term in possibilities:
                    matching_cols = [col for col in self.df.columns if col.lower() in possibilities]
                    if matching_cols:
                        return matching_cols[0]
            return None
        except Exception as e:
            print(f"Error in get_matching_column: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return None

    def translate_prompt(self, prompt: str) -> str:
        try:
            translated_prompt = prompt.lower()
            for category, possibilities in self.column_mappings.items():
                for term in possibilities:
                    if term in translated_prompt:
                        actual_col = self.get_matching_column(term)
                        if actual_col:
                            translated_prompt = translated_prompt.replace(term, actual_col)
            return translated_prompt
        except Exception as e:
            print(f"Error in translate_prompt: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return prompt

    def load_file(self, file_content, file_name=None, file_type=None) -> bool:
        try:
            if file_type == 'csv' or (file_name and file_name.endswith('.csv')):
                self.df = pd.read_csv(file_content)
                self.file_type = 'csv'
                self.sheet_names = []
                return True
            elif file_type == 'excel' or (file_name and file_name.endswith(('.xlsx', '.xls'))):
                self.excel_file = file_content
                
                # Get all sheet names
                with pd.ExcelFile(file_content) as xls:
                    self.sheet_names = xls.sheet_names
                
                if not self.sheet_names:
                    return False
                
                # Load the first sheet by default
                self.df = pd.read_excel(file_content, sheet_name=self.sheet_names[0])
                self.file_type = 'excel'
                self._convert_dates()
                return True
        except Exception as e:
            print(f"Error loading file: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return False
    def load_sheet(self, sheet_name: str) -> bool:
        """Load a specific sheet from the already uploaded Excel file"""
        try:
            if self.file_type != 'excel' or self.excel_file is None:
                return False
            
            if sheet_name not in self.sheet_names:
                return False
            
            # Load the requested sheet
            self.df = pd.read_excel(self.excel_file, sheet_name=sheet_name)
            self._convert_dates()
            return True
        except Exception as e:
            print(f"Error loading sheet: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return False
            
    def get_sheet_names(self) -> List[str]:
        """Return the list of available sheet names"""
        return self.sheet_names
    
    def modify_code_for_assignment(self, code: str) -> str:
        try:
            code = code.strip()
            lines = code.split('\n')
            modified_lines = []
            for line in lines:
                line = line.strip()
                if line.startswith('df.'):
                    modifying_operations = [
                        '.groupby', '.sort_values', '.reset_index', '.merge', '.join', '.assign',
                        '.drop', '.rename', '.replace', '.fillna', '.dropna', '.set_index',
                        '.agg', '.aggregate', '.pivot', '.melt', '.filter', '.transform'
                    ]
                    if any(op in line for op in modifying_operations) and not line.startswith('df ='):
                        line = 'df = ' + line
                modified_lines.append(line)
            return '\n'.join(modified_lines)
        except Exception as e:
            print(f"Error in modify_code_for_assignment: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return code

    def execute_with_capture(self, code, df_to_use=None):
        import sys
        # Use the provided dataframe or a copy of self.df if none provided
        if df_to_use is None:
            df_to_use = self.df.copy()
            
        local_dict = {'df': df_to_use.copy(), 'pd': pd, 'np': np}
        output_buffer = io.StringIO()
        original_stdout = sys.stdout
        sys.stdout = output_buffer
        try:
            exec(code, globals(), local_dict)
            modified_df = local_dict['df']
            printed_output = output_buffer.getvalue()
            return {
                'success': True,
                'data': modified_df,
                'printed_output': printed_output,
                'code': code
            }
        except Exception as e:
            print(f"Error in execute_with_capture: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return {
                'success': False,
                'error': str(e),
                'code': code
            }
        finally:
            sys.stdout = original_stdout

    def _convert_dates(self):
        try:
            date_columns = []
            for col in self.df.columns:
                if any(date_term in col.lower() for date_term in self.column_mappings['date']):
                    date_columns.append(col)
                elif self.df[col].dtype == 'object':
                    sample = self.df[col].dropna().head(1).iloc[0] if not self.df[col].empty else ''
                    if isinstance(sample, str) and any(c.isdigit() for c in sample):
                        try:
                            pd.to_datetime(self.df[col].head(1), format='mixed')
                            date_columns.append(col)
                        except:
                            continue
            for col in date_columns:
                try:
                    self.df[col] = pd.to_datetime(self.df[col], format='mixed', errors='coerce')
                except:
                    try:
                        self.df[col] = pd.to_datetime(self.df[col], format='mixed', dayfirst=True, errors='coerce')
                    except:
                        continue
        except Exception as e:
            print(f"Error in _convert_dates: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
    
    
    def get_data_summary(self) -> Dict:
        try:
            if self.df is None:
                return {}
            numeric_stats = self.df.describe().to_dict()
            for col in numeric_stats:
                for stat, value in numeric_stats[col].items():
                    if pd.isna(value):  # Check if value is NaN
                        numeric_stats[col][stat] = None
                        
            summary = {
                'total_rows': len(self.df),
                'total_columns': len(self.df.columns),
                'missing_values': self.df.isnull().sum().to_dict(),
                'column_types': self.df.dtypes.astype(str).to_dict(),
                'numeric_columns': list(self.df.select_dtypes(include=['number']).columns),
                'categorical_columns': list(self.df.select_dtypes(include=['object']).columns),
                'date_columns': list(self.df.select_dtypes(include=['datetime64']).columns),
                'numeric_stats': numeric_stats
            }
            return summary
        except Exception as e:
            print(f"Error in get_data_summary: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return {}

    def execute_operation(self, prompt: str, model: str = "gpt-4-128k") -> Dict[str, Any]:
        if not self.chat_module:
            return {'success': False, 'error': 'Chat module not initialized'}
        try:
            # Track the current query in chat history for context
            if not hasattr(self, 'chat_history') or self.chat_history is None:
                self.chat_history = []
            self.chat_history.append({"role": "user", "content": prompt})
            
            # Use a smarter translation method that preserves word boundaries
            translated_prompt = self.translate_prompt(prompt)
            
            # Create a copy of the original dataframe for this operation
            original_df = self.df.copy()
            
            # Check if the prompt is in Japanese
            is_japanese_query = self.is_japanese(prompt)
            
            # Include recent chat history for better context
            recent_history = self.chat_history[-5:] if len(self.chat_history) > 5 else self.chat_history
            history_context = "\n".join([f"{h['role']}: {h['content']}" for h in recent_history])
            
            system_prompt = f"""
            You are a data analysis assistant. Convert the following natural language request into Python code using pandas.

            DataFrame Information:
            - Columns: {original_df.columns.tolist()}
            - Data Types: {original_df.dtypes.astype(str).to_dict()}
            - Sample Data: {original_df.head(5).to_dict()}

            {"The request is in Japanese. Understand it and generate appropriate Python code." if is_japanese_query else ""}

            Guidelines:
            Make sure code is returned with proper Python indentation
            * Try to avoid if statements*
            STRICTLY do not replace with actual DataFrame
            1. Use only available columns
            2. Handle data types appropriately
            3. Return executable Python code with print() statements
            4. Include descriptive comments {"in Japanese" if is_japanese_query else ""} 
            5. Only run Python logic, no need to load data in DataFrame things.
            6. Use 'df' as DataFrame name
            7. Ensure proper type casting
            8. Always assign results back to 'df' for modifications
            9. Never assign any data or sample DataFrame to DataFrame
            10. Note to be strictly followed: Only return Python code.
            11. IMPORTANT: Each query should be processed independently. Do not filter the data cumulatively based on previous queries.
            12. Start with the complete original dataset for each new query.

            Recent conversation history for context (but process THIS query independently):
            {history_context}

            Current Request: {translated_prompt}
            """
            
            response = self.chat_module.chat_completion(system_prompt)
#             ```python
# AI-generated code
# df = df.groupby('product')['revenue'].sum().sort_values(ascending=False)
# print(df)
            if 'choices' in response and len(response['choices']) > 0:
                response_content = response['choices'][0]['message']['content']
                # Extract code between triple backticks
                start = response_content.find('```python') 
                if start == -1:  # If '```python' not found
                    start = response_content.find('```')
                if start != -1:
                    start += len('```python') if '```python' in response_content[start:start+10] else len('```')
                    end = response_content.find('```', start)
                    if end != -1:
                        code = response_content[start:end].strip()
                    else:
                        code = response_content[start:].strip()
                else:
                    code = response_content  # If no code blocks, use entire content
                    
                code = self.modify_code_for_assignment(code)
                
                # Use execute_with_capture with the copy of the original dataframe
                result = self.execute_with_capture(code, original_df)
                
                if result['success']:
                    # Record the response in chat history
                    self.chat_history.append({"role": "assistant", "content": f"Analysis executed. Results: {result['printed_output'][:100]}..."})
                
                return result
            else:
                return {
                    'success': False,
                    'error': f"Error in API response: {response}",
                    'code': None
                }
        except Exception as e:
            print(f"Error in execute_operation: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return {
                'success': False,
                'error': str(e),
                'code': code if 'code' in locals() else None
            }
        
    def is_japanese(self, text):
            """Detect if the text contains Japanese characters"""
            # Unicode ranges for Japanese characters
            japanese_ranges = [
                (0x3040, 0x309F),  # Hiragana
                (0x30A0, 0x30FF),  # Katakana
                (0x4E00, 0x9FFF),  # Kanji (CJK Unified Ideographs)
                (0xFF66, 0xFF9F),  # Half-width Katakana
            ]
            
            for char in text:
                code = ord(char)
                for start, end in japanese_ranges:
                    if start <= code <= end:
                        return True
            return False

    def final_answer(self, prompt: str, model: str = "gpt-4-128k") -> Dict[str, Any]:
            if not self.chat_module:
                return {'success': False, 'error': 'Chat module not initialized'}
            try:
                if self.df is None:
                    return {"success": False, "error": "No data has been loaded yet"}
                    
                # Execute the operation but don't persistently modify self.df
                operation_result = self.execute_operation(prompt)
                    
                if not operation_result['success']:
                    return {
                        "success": False,
                        "error": f"Analysis failed: {operation_result.get('error', 'Unknown error')}"
                    }
                    
                analysis_output = operation_result.get('printed_output', '')
                
                # Check if the prompt is in Japanese
                is_japanese_query = self.is_japanese(prompt)
                language_instruction = "in Japanese" if is_japanese_query else ""
                
                system_prompt = f"""
                
                As a data analyst, provide specific insights {language_instruction} on: "{prompt}" based on the analysis results: "{analysis_output}"

                FORMAT REQUIREMENTS:
                1. Provide exactly 4-5 key data points
                2. Each point must be separated by double line breaks for proper rendering
                3. Each point must start with an all-caps heading followed by a colon (e.g., "VOLUME:" or "総量:" if responding in Japanese)
                4. DO NOT include the word "HEADING" in your response
                5. Each insight must include specific data analysis, not just generic observations
                6. When possible, include:
                - Comparisons with historical data
                - Percentages or growth metrics
                - Time-based observations
                - Distribution analysis
                - Forward-looking projections
                
                {f"IMPORTANT: Please write your entire response in Japanese as the client is Japanese." if is_japanese_query else ""}

                Example format in English:
                VOLUME: Total of 256,482 units sold, representing a 12% increase over previous quarter.

                DISTRIBUTION: Top 3 products account for 42% of total sales volume, indicating product concentration.

                Example format in Japanese (if input is Japanese):
                総量: 合計256,482ユニットが販売され、前四半期比で12%の増加を示しています。

                流通: 上位3製品が総売上高の42%を占めており、商品の集中を示しています。

                Your response should be data-driven and specific, not theoretical or generic.
                {f"Remember to write your entire response in Japanese." if is_japanese_query else ""}
                """
                    
                try:
                    # Use default model from chat_japan.py
                    response = self.chat_module.chat_completion(system_prompt)
                        
                    if 'choices' in response and len(response['choices']) > 0:
                        response_text = response['choices'][0]['message']['content']
                            
                        return {
                            "success": True,
                            "analysis": {
                                "question": prompt,
                                "results": analysis_output,
                                "insights": response_text,
                                "language": "ja" if is_japanese_query else "en"
                            },
                            "code": operation_result.get('code', '')
                        }
                    else:
                        return {
                            "success": False,
                            "error": f"Error in API response: {response}",
                            "analysis": {
                                "question": prompt,
                                "results": analysis_output
                            }
                        }
                        
                except Exception as model_error:
                    print(f"Error generating insights: {str(model_error)}")
                    print(f"Traceback: {traceback.format_exc()}")
                        
                    return {
                        "success": False,
                        "error": f"Error generating insights: {str(model_error)}",
                        "analysis": {
                            "question": prompt,
                            "results": analysis_output
                        }
                    }
                    
            except Exception as e:
                print(f"Error in final_answer: {str(e)}")
                print(f"Traceback: {traceback.format_exc()}")
                    
                return {
                    "success": False,
                    "error": f"Error in analysis: {str(e)}"
                }

    def suggest_analysis(self) -> List[str]:
        try:
            suggestions = []
            if self.df is None:
                return []

            columns = set(col.lower() for col in self.df.columns)
            
            date_terms = self.column_mappings['date']
            product_terms = self.column_mappings['product']
            customer_terms = self.column_mappings['customer']
            
            if any(any(date_term in col for date_term in date_terms) for col in columns):
                suggestions.append("Analyze trends over time")
                
            if any(any(product_term in col for product_term in product_terms) for col in columns):
                suggestions.append("Product performance analysis")
                
            if any(any(customer_term in col for customer_term in customer_terms) for col in columns):
                suggestions.append("Customer segmentation")
                
            # Add more suggestions based on data structure
            if len(suggestions) < 3:
                if len(self.df.select_dtypes(include=['number']).columns) > 0:
                    suggestions.append("Statistical summary of numerical columns")
                
            return suggestions
            
        except Exception as e:
            print(f"Error in suggest_analysis: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return []

    def validate_data(self) -> Dict[str, Any]:
        try:
            if self.df is None:
                return {}
                
            issues = {
                'missing_values': self.df.isnull().sum().to_dict(),
                'duplicates': len(self.df) - len(self.df.drop_duplicates()),
                'outliers': self._detect_outliers(),
                'data_types': {k: str(v) for k, v in self.df.dtypes.to_dict().items()}  # Convert dtypes to strings
            }
            
            return issues
            
        except Exception as e:
            print(f"Error in validate_data: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return {}

    def _detect_outliers(self) -> Dict[str, int]:
        try:
            outliers = {}
            
            for col in self.df.select_dtypes(include=[np.number]).columns:
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers[col] = len(self.df[(self.df[col] < (Q1 - 1.5 * IQR)) | (self.df[col] > (Q3 + 1.5 * IQR))])
                
            return outliers
            
        except Exception as e:
            print(f"Error in _detect_outliers: {str(e)}")
            print(f"Traceback: {traceback.format_exc()}")
            return {}

    def get_dataframe_preview(self, rows=5):
        """Return a preview of the dataframe as JSON"""
        if self.df is None:
            return []
        return self.df.head(rows).to_dict(orient='records')

    def get_all_data(self):
        """Return all data as JSON"""
        if self.df is None:
            return []
        return self.df.to_dict(orient='records')


# Define Pydantic models for API requests and responses
class PromptRequest(BaseModel):
    prompt: str
    model: str = "gpt-4-128k"  

class ApiResponse(BaseModel):
    success: bool
    data: Optional[Dict] = None
    error: Optional[str] = None

# Setup FastAPI app with session management
app = FastAPI(title="Data Analysis API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session storage for DataAnalyzer instances
sessions = {}

# Helper function to get session DataAnalyzer
def get_analyzer(session_id: str):
    if session_id not in sessions:
        sessions[session_id] = DataAnalyzer(chat_module=chat_module)
    return sessions[session_id]

# Routes
@app.get("/sheets")
async def get_sheets(session_id: str):
    """Get available sheet names for an Excel file"""
    analyzer = get_analyzer(session_id)
    
    if analyzer.file_type != 'excel':
        raise HTTPException(status_code=400, detail="The uploaded file is not an Excel file")
    
    return {
        "success": True,
        "sheets": analyzer.get_sheet_names()
    }

@app.post("/select-sheet")
async def select_sheet(session_id: str, sheet_name: str = Form(...)):
    """Select a specific sheet from an Excel file"""
    analyzer = get_analyzer(session_id)
    
    if analyzer.file_type != 'excel':
        raise HTTPException(status_code=400, detail="The uploaded file is not an Excel file")
    
    if sheet_name not in analyzer.get_sheet_names():
        raise HTTPException(status_code=400, detail=f"Sheet '{sheet_name}' not found")
    
    success = analyzer.load_sheet(sheet_name)
    
    if success:
        return {
            "success": True,
            "message": f"Successfully loaded sheet '{sheet_name}'"
        }
    else:
        raise HTTPException(status_code=500, detail=f"Failed to load sheet '{sheet_name}'")
@app.post("/upload")
async def upload_file(file: UploadFile = File(...), session_id: str = Form(None)):
    # Generate a new session ID if not provided
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # Get file content
    content = await file.read()
    file_io = io.BytesIO(content)
    
    # Get or create analyzer for this session
    analyzer = get_analyzer(session_id)
    
    # Load the file content
    success = analyzer.load_file(file_io, file_name=file.filename)
    
    if success:
        response = {
            "success": True,
            "session_id": session_id,
            "message": f"Successfully loaded {file.filename}"
        }
        
        # Add sheet information for Excel files
        if analyzer.file_type == 'excel' and analyzer.sheet_names:
            response["is_excel"] = True
            response["sheets"] = analyzer.sheet_names
            response["current_sheet"] = analyzer.sheet_names[0]
        
        return response
    else:
        raise HTTPException(
            status_code=400, 
            detail=f"Failed to load {file.filename}. Please check the file format."
        )
@app.post("/prompt")
async def process_prompt(request: PromptRequest, session_id: str):
    analyzer = get_analyzer(session_id)
    
    if analyzer.df is None:
        raise HTTPException(status_code=400, detail="No data loaded. Please upload a file first.")
    
    # Pass the model to final_answer but let it use the default if needed
    result = analyzer.final_answer(request.prompt)
    return result

@app.get("/preview")
async def get_preview(session_id: str, rows: int = 5):
    analyzer = get_analyzer(session_id)
    
    if analyzer.df is None:
        raise HTTPException(status_code=400, detail="No data loaded. Please upload a file first.")
    
    return {
        "success": True,
        "data": analyzer.get_dataframe_preview(rows)
    }

@app.get("/summary")
async def get_summary(session_id: str):
    analyzer = get_analyzer(session_id)
    
    if analyzer.df is None:
        raise HTTPException(status_code=400, detail="No data loaded. Please upload a file first.")
    
    return {
        "success": True,
        "data": analyzer.get_data_summary()
    }

@app.get("/suggestions")
async def get_suggestions(session_id: str):
    analyzer = get_analyzer(session_id)
    
    if analyzer.df is None:
        raise HTTPException(status_code=400, detail="No data loaded. Please upload a file first.")
    
    return {
        "success": True,
        "data": analyzer.suggest_analysis()
    }

@app.get("/quality")
async def get_quality_check(session_id: str):
    analyzer = get_analyzer(session_id)
    
    if analyzer.df is None:
        raise HTTPException(status_code=400, detail="No data loaded. Please upload a file first.")
    
    return CustomJSONResponse(content={
        "success": True,
        "data": analyzer.validate_data()
    })

# @app.post("/visualize")
# async def generate_visualization(request: VisualizationRequest):
#     try:
#         # Get analyzer for this session
#         analyzer = get_analyzer(request.session_id)
        
#         if analyzer.df is None:
#             raise HTTPException(status_code=400, detail="No data loaded. Please upload a file first.")
        
#         # Use the visualizer to process the prompt
#         result = visualizer.process_visualization_prompt(analyzer.df, request.prompt)
        
#         if not result['success']:
#             raise HTTPException(status_code=400, detail=result.get('error', 'Failed to generate visualization'))
        
#         return CustomJSONResponse(content=result)
#     except Exception as e:
#         print(f"Error generating visualization: {str(e)}")
#         print(f"Traceback: {traceback.format_exc()}")
#         raise HTTPException(status_code=500, detail=f"Error generating visualization: {str(e)}")

# @app.get("/visualization/suggestions")
# async def get_visualization_suggestions(session_id: str):
#     """Get chart type suggestions based on the dataset"""
#     try:
#         analyzer = get_analyzer(session_id)
        
#         if analyzer.df is None:
#             raise HTTPException(status_code=400, detail="No data loaded. Please upload a file first.")
#         recommendations = visualizer.get_recommended_charts(analyzer.df)
#         example_prompts = visualizer.generate_example_prompts(analyzer.df)
        
#         return {
#             "success": True,
#             "recommendations": recommendations,
#             "example_prompts": example_prompts,
#             "available_chart_types": visualizer.get_chart_types()
#         }
#     except Exception as e:
#         print(f"Error getting visualization suggestions: {str(e)}")
#         print(f"Traceback: {traceback.format_exc()}")
#         raise HTTPException(status_code=500, detail=f"Error getting visualization suggestions: {str(e)}")

# @app.get("/visualization/chart-types")
# async def get_chart_types():
#     """Get available chart types with descriptions"""
#     try:
#         return {
#             "success": True,
#             "chart_types": visualizer.get_chart_types()
#         }
#     except Exception as e:
#         print(f"Error getting chart types: {str(e)}")
#         print(f"Traceback: {traceback.format_exc()}")
#         raise HTTPException(status_code=500, detail=f"Error getting chart types: {str(e)}")
# @app.get("/healthcheck")
# async def health_check():
#     """Simple endpoint to check if the API is running"""
#     return {"status": "ok", "message": "Data Analysis API is running"}
# @app.on_event("startup")
# async def startup_event():
#     print("Starting Data Analysis API")
# @app.on_event("shutdown")
# async def shutdown_event():
#     print("Shutting down Data Analysis API")
#     sessions.clear()

# @app.get("/")
# def root():
#     return {"message": "Hello World"}

if __name__ == '__main__':
    uvicorn.run('main:app', port=8000)
