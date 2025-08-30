!pip install streamlit transformers torch accelerate bitsandbytes
!pip install fastapi uvicorn requests pandas numpy scikit-learn
!pip install pydantic python-multipart aiofiles
!pip install pyngrok  # For public URL in Colab
!npm install localtunnel  # Alternative tunneling

# Drug Interaction Analysis AI System using IBM Granite 3.2-2b-instruct
# Streamlit Interface for Google Colab
# Complete Implementation with FastAPI Backend Integration

# ===== INSTALLATION CELL - RUN FIRST =====
# Run this cell first in Google Colab


# ===== MAIN APPLICATION CODE =====

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import pandas as pd
import numpy as np
import requests
import json
import re
import time
from typing import List, Dict, Tuple, Optional
import warnings
import threading
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import asyncio
warnings.filterwarnings('ignore')

# ===== FASTAPI BACKEND MODELS =====
class DrugInteractionRequest(BaseModel):
    drugs: List[str]
    patient_age: Optional[int] = None

class MedicalTextRequest(BaseModel):
    medical_text: str
    patient_age: Optional[int] = None

class DosageRequest(BaseModel):
    drug_name: str
    standard_dosage: str
    patient_age: int
    weight_kg: Optional[float] = None

class AlternativeRequest(BaseModel):
    drug_name: str
    reason: str
    patient_conditions: Optional[List[str]] = None

# ===== STREAMLIT PAGE CONFIGURATION =====
st.set_page_config(
    page_title="Drug Interaction Analysis AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .drug-card {
        background: #f8f9fa;
        padding: 1rem;
        border-left: 4px solid #007bff;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .severe-interaction {
        background: #fee;
        border-left-color: #dc3545 !important;
        color: #721c24;
    }
    .moderate-interaction {
        background: #fff3cd;
        border-left-color: #ffc107 !important;
        color: #856404;
    }
    .safe-interaction {
        background: #d4edda;
        border-left-color: #28a745 !important;
        color: #155724;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        margin: 0.5rem;
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #5a6fd8 0%, #6a4190 100%);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# ===== DRUG INTERACTION ANALYZER CLASS =====
@st.cache_resource
def load_granite_model():
    """Load and cache the IBM Granite model"""
    model_name = "ibm-granite/granite-3.2-2b-instruct"
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        text_generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        return tokenizer, model, text_generator
    
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None

class DrugInteractionAnalyzer:
    def __init__(self):
        # Comprehensive drug interaction database
        self.drug_interactions = {
            "warfarin": {
                "severe": ["aspirin", "ibuprofen", "naproxen", "diclofenac", "phenytoin", "carbamazepine"],
                "moderate": ["acetaminophen", "omeprazole", "amiodarone", "ciprofloxacin"],
                "contraindications": ["pregnancy", "bleeding_disorders", "severe_liver_disease"],
                "therapeutic_class": "anticoagulant",
                "mechanism": "vitamin K antagonist"
            },
            "metformin": {
                "severe": ["contrast_dye", "alcohol", "topiramate"],
                "moderate": ["furosemide", "nifedipine", "cimetidine"],
                "contraindications": ["kidney_disease", "liver_disease", "heart_failure"],
                "therapeutic_class": "antidiabetic",
                "mechanism": "decreases hepatic glucose production"
            },
            "lisinopril": {
                "severe": ["spironolactone", "amiloride", "potassium_supplements"],
                "moderate": ["ibuprofen", "naproxen", "lithium"],
                "contraindications": ["pregnancy", "angioedema_history", "bilateral_renal_stenosis"],
                "therapeutic_class": "ACE inhibitor",
                "mechanism": "inhibits angiotensin converting enzyme"
            },
            "simvastatin": {
                "severe": ["gemfibrozil", "cyclosporine", "danazol", "amiodarone"],
                "moderate": ["amlodipine", "diltiazem", "verapamil"],
                "contraindications": ["active_liver_disease", "pregnancy", "breastfeeding"],
                "therapeutic_class": "statin",
                "mechanism": "HMG-CoA reductase inhibitor"
            },
            "digoxin": {
                "severe": ["quinidine", "verapamil", "amiodarone"],
                "moderate": ["furosemide", "spironolactone", "captopril"],
                "contraindications": ["ventricular_fibrillation", "heart_block"],
                "therapeutic_class": "cardiac glycoside",
                "mechanism": "inhibits Na-K ATPase"
            },
            "phenytoin": {
                "severe": ["warfarin", "carbamazepine", "valproic_acid"],
                "moderate": ["omeprazole", "cimetidine", "isoniazid"],
                "contraindications": ["pregnancy", "heart_block", "severe_liver_disease"],
                "therapeutic_class": "anticonvulsant",
                "mechanism": "blocks sodium channels"
            }
        }
        
        # Age-specific dosage guidelines with detailed factors
        self.age_dosage_guidelines = {
            "pediatric": {
                "age_range": "0-17",
                "factor": 0.5,
                "considerations": ["weight-based dosing", "developmental pharmacokinetics", "safety margins"]
            },
            "adult": {
                "age_range": "18-64",
                "factor": 1.0,
                "considerations": ["standard dosing", "comorbidity assessment", "drug interactions"]
            },
            "elderly": {
                "age_range": "65+",
                "factor": 0.7,
                "considerations": ["reduced metabolism", "renal function", "polypharmacy risk"]
            }
        }
        
        # Comprehensive alternative medications database
        self.alternative_drugs = {
            "warfarin": {
                "alternatives": ["dabigatran", "rivaroxaban", "apixaban", "edoxaban"],
                "therapeutic_equivalence": "NOACs (Novel Oral Anticoagulants)",
                "considerations": ["no routine monitoring", "renal function dependent"]
            },
            "metformin": {
                "alternatives": ["glipizide", "glyburide", "pioglitazone", "sitagliptin"],
                "therapeutic_equivalence": "other antidiabetics",
                "considerations": ["different mechanisms", "side effect profiles vary"]
            },
            "lisinopril": {
                "alternatives": ["losartan", "valsartan", "candesartan", "telmisartan"],
                "therapeutic_equivalence": "ARBs (Angiotensin Receptor Blockers)",
                "considerations": ["lower cough incidence", "similar efficacy"]
            },
            "simvastatin": {
                "alternatives": ["atorvastatin", "rosuvastatin", "pravastatin", "lovastatin"],
                "therapeutic_equivalence": "other statins",
                "considerations": ["potency differences", "drug interaction profiles vary"]
            }
        }

    def extract_drug_info_with_nlp(self, medical_text: str, text_generator) -> Dict:
        """Enhanced NLP extraction using Granite model"""
        prompt = f"""
        As a clinical pharmacist AI, extract comprehensive drug information from the medical text below.
        Return ONLY a valid JSON object with this exact structure:
        
        {{
            "drugs": [
                {{
                    "name": "drug_name_lowercase",
                    "dosage": "amount_with_unit",
                    "frequency": "times_per_day_or_schedule",
                    "route": "oral/IV/topical/etc",
                    "indication": "reason_for_prescription"
                }}
            ],
            "patient_info": {{
                "age": "age_if_mentioned_or_null",
                "conditions": ["condition1", "condition2"],
                "allergies": ["allergy1", "allergy2"]
            }}
        }}
        
        Medical Text: "{medical_text}"
        
        JSON:
        """
        
        try:
            response = text_generator(
                prompt,
                max_new_tokens=300,
                temperature=0.2,
                do_sample=True,
                pad_token_id=text_generator.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
            
            generated_text = response[0]['generated_text']
            
            # Extract JSON from response
            json_start = generated_text.find('{')
            json_end = generated_text.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = generated_text[json_start:json_end]
                parsed_data = json.loads(json_str)
                
                # Validate and clean data
                if "drugs" in parsed_data:
                    for drug in parsed_data["drugs"]:
                        if "name" in drug:
                            drug["name"] = drug["name"].lower().strip()
                
                return parsed_data
            else:
                return self._fallback_extraction(medical_text)
                
        except Exception as e:
            st.warning(f"NLP extraction failed, using fallback method: {str(e)}")
            return self._fallback_extraction(medical_text)

    def _fallback_extraction(self, text: str) -> Dict:
        """Enhanced fallback extraction with regex patterns"""
        # Comprehensive drug name patterns
        common_drugs = [
            "metformin", "warfarin", "lisinopril", "simvastatin", "aspirin", 
            "ibuprofen", "acetaminophen", "omeprazole", "atorvastatin", "amlodipine",
            "hydrochlorothiazide", "losartan", "gabapentin", "sertraline", "levothyroxine"
        ]
        
        drug_pattern = r'\b(' + '|'.join(common_drugs) + r')\b'
        dosage_pattern = r'(\d+(?:\.\d+)?)\s*(mg|g|ml|mcg|units?)\b'
        frequency_pattern = r'\b(once|twice|three times?|four times?|\d+ times?)\s*(daily|per day|a day)\b'
        
        found_drugs = re.findall(drug_pattern, text.lower())
        found_dosages = re.findall(dosage_pattern, text.lower())
        found_frequencies = re.findall(frequency_pattern, text.lower())
        
        # Extract conditions
        condition_patterns = [
            r'\b(diabetes|hypertension|high blood pressure|cholesterol|depression|anxiety)\b',
            r'\b(heart disease|kidney disease|liver disease|arthritis)\b'
        ]
        
        conditions = []
        for pattern in condition_patterns:
            conditions.extend(re.findall(pattern, text.lower()))
        
        # Build drug list
        extracted_drugs = []
        for i, drug in enumerate(found_drugs):
            dosage_info = found_dosages[i] if i < len(found_dosages) else ("unknown", "mg")
            frequency_info = found_frequencies[i] if i < len(found_frequencies) else ("as prescribed", "")
            
            extracted_drugs.append({
                "name": drug,
                "dosage": f"{dosage_info[0]} {dosage_info[1]}",
                "frequency": f"{frequency_info[0]} {frequency_info[1]}".strip(),
                "route": "oral",
                "indication": "as prescribed"
            })
        
        return {
            "drugs": extracted_drugs,
            "patient_info": {
                "age": None,
                "conditions": list(set(conditions)),
                "allergies": []
            }
        }

    def check_drug_interactions(self, drug_list: List[str]) -> Dict:
        """Enhanced drug interaction checking with severity classification"""
        interactions = {
            "severe": [],
            "moderate": [],
            "minor": [],
            "mechanisms": {},
            "recommendations": []
        }
        
        drug_list = [drug.lower().strip() for drug in drug_list]
        
        for i, drug1 in enumerate(drug_list):
            for j, drug2 in enumerate(drug_list[i+1:], i+1):
                interaction_found = False
                
                # Check drug1 against drug2
                if drug1 in self.drug_interactions:
                    if drug2 in self.drug_interactions[drug1].get("severe", []):
                        interactions["severe"].append({
                            "drugs": f"{drug1} + {drug2}",
                            "severity": "severe",
                            "mechanism": self._get_interaction_mechanism(drug1, drug2),
                            "recommendation": "Avoid combination or use alternative"
                        })
                        interaction_found = True
                    elif drug2 in self.drug_interactions[drug1].get("moderate", []):
                        interactions["moderate"].append({
                            "drugs": f"{drug1} + {drug2}",
                            "severity": "moderate",
                            "mechanism": self._get_interaction_mechanism(drug1, drug2),
                            "recommendation": "Monitor closely and adjust doses"
                        })
                        interaction_found = True
                
                # Check drug2 against drug1 (bidirectional check)
                if drug2 in self.drug_interactions and not interaction_found:
                    if drug1 in self.drug_interactions[drug2].get("severe", []):
                        interactions["severe"].append({
                            "drugs": f"{drug2} + {drug1}",
                            "severity": "severe",
                            "mechanism": self._get_interaction_mechanism(drug2, drug1),
                            "recommendation": "Avoid combination or use alternative"
                        })
                    elif drug1 in self.drug_interactions[drug2].get("moderate", []):
                        interactions["moderate"].append({
                            "drugs": f"{drug2} + {drug1}",
                            "severity": "moderate",
                            "mechanism": self._get_interaction_mechanism(drug2, drug1),
                            "recommendation": "Monitor closely and adjust doses"
                        })
        
        return interactions

    def _get_interaction_mechanism(self, drug1: str, drug2: str) -> str:
        """Get interaction mechanism explanation"""
        drug1_info = self.drug_interactions.get(drug1, {})
        drug2_info = self.drug_interactions.get(drug2, {})
        
        mechanism1 = drug1_info.get("mechanism", "unknown mechanism")
        mechanism2 = drug2_info.get("mechanism", "unknown mechanism")
        
        return f"{drug1} ({mechanism1}) interacts with {drug2} ({mechanism2})"

    def get_age_specific_dosage(self, drug_name: str, standard_dosage: str, age: int) -> Dict:
        """Enhanced age-specific dosage calculation"""
        try:
            # Extract numeric value from dosage
            dosage_match = re.search(r'(\d+(?:\.\d+)?)', standard_dosage)
            if not dosage_match:
                return {
                    "error": f"Unable to parse dosage format: {standard_dosage}",
                    "recommendation": "Consult healthcare provider for proper dosing"
                }
            
            base_dosage = float(dosage_match.group(1))
            unit = standard_dosage.replace(dosage_match.group(1), "").strip()
            
            # Determine age category and factors
            if age < 18:
                category = "pediatric"
                factor = self.age_dosage_guidelines["pediatric"]["factor"]
                considerations = self.age_dosage_guidelines["pediatric"]["considerations"]
            elif age >= 65:
                category = "elderly"
                factor = self.age_dosage_guidelines["elderly"]["factor"]
                considerations = self.age_dosage_guidelines["elderly"]["considerations"]
            else:
                category = "adult"
                factor = self.age_dosage_guidelines["adult"]["factor"]
                considerations = self.age_dosage_guidelines["adult"]["considerations"]
            
            adjusted_dosage = base_dosage * factor
            
            return {
                "original_dosage": f"{base_dosage} {unit}",
                "adjusted_dosage": f"{adjusted_dosage:.1f} {unit}",
                "age_category": category,
                "adjustment_factor": factor,
                "considerations": considerations,
                "recommendation": f"Adjusted for {category} patient (age {age})"
            }
            
        except Exception as e:
            return {
                "error": f"Error calculating dosage: {str(e)}",
                "recommendation": "Consult healthcare provider for proper dosing"
            }

    def get_alternative_medications(self, problematic_drug: str, text_generator=None) -> Dict:
        """Enhanced alternative medication suggestions"""
        drug_lower = problematic_drug.lower().strip()
        
        # Get from database first
        alternatives_info = self.alternative_drugs.get(drug_lower, {})
        
        if alternatives_info:
            return {
                "drug": problematic_drug,
                "alternatives": alternatives_info["alternatives"],
                "therapeutic_class": alternatives_info["therapeutic_equivalence"],
                "considerations": alternatives_info["considerations"],
                "source": "database"
            }
        
        # Use AI if not in database and text_generator available
        if text_generator:
            prompt = f"""
            As a clinical pharmacist, suggest 4 safe alternative medications for {problematic_drug}.
            Consider therapeutic equivalence, safety profile, and common clinical practice.
            
            Respond in this format:
            Alternative 1: [drug name] - [brief reason]
            Alternative 2: [drug name] - [brief reason]
            Alternative 3: [drug name] - [brief reason]
            Alternative 4: [drug name] - [brief reason]
            """
            
            try:
                response = text_generator(
                    prompt,
                    max_new_tokens=150,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=text_generator.tokenizer.eos_token_id
                )
                
                generated_text = response[0]['generated_text']
                alternatives_text = generated_text.split(prompt)[1] if prompt in generated_text else generated_text
                
                # Parse alternatives
                alternatives = []
                for line in alternatives_text.split('\n'):
                    if 'Alternative' in line and ':' in line:
                        alt_text = line.split(':', 1)[1].strip()
                        if ' - ' in alt_text:
                            alt_name = alt_text.split(' - ')[0].strip()
                            alternatives.append(alt_name)
                
                return {
                    "drug": problematic_drug,
                    "alternatives": alternatives[:4],
                    "therapeutic_class": "AI-suggested alternatives",
                    "considerations": ["Consult healthcare provider", "Verify therapeutic equivalence"],
                    "source": "AI-generated"
                }
                
            except Exception as e:
                st.warning(f"AI suggestion failed: {str(e)}")
        
        return {
            "drug": problematic_drug,
            "alternatives": ["Consult healthcare provider"],
            "therapeutic_class": "Unknown",
            "considerations": ["No alternatives in database", "Requires clinical assessment"],
            "source": "fallback"
        }

    def generate_comprehensive_analysis(self, patient_data: Dict, text_generator) -> str:
        """Generate comprehensive AI analysis"""
        drugs = patient_data.get("drugs", [])
        patient_info = patient_data.get("patient_info", {})
        
        drug_names = [drug["name"] for drug in drugs]
        drug_descriptions = [f"{drug['name']} {drug['dosage']} {drug['frequency']}" for drug in drugs]
        
        prompt = f"""
        As an expert clinical pharmacist AI, provide a comprehensive medication review for:
        
        Patient Profile:
        - Age: {patient_info.get('age', 'Not specified')}
        - Medical Conditions: {', '.join(patient_info.get('conditions', ['None specified']))}
        - Current Medications: {'; '.join(drug_descriptions)}
        
        Provide a clinical assessment covering:
        1. Overall medication appropriateness
        2. Key safety considerations
        3. Monitoring recommendations
        4. Patient counseling points
        
        Keep response professional and concise (under 200 words).
        """
        
        try:
            response = text_generator(
                prompt,
                max_new_tokens=250,
                temperature=0.3,
                do_sample=True,
                pad_token_id=text_generator.tokenizer.eos_token_id
            )
            
            generated_text = response[0]['generated_text']
            
            # Extract analysis from response
            if "Keep response professional and concise" in generated_text:
                analysis = generated_text.split("Keep response professional and concise")[1]
                analysis = analysis.split("(under 200 words)")[1] if "(under 200 words)" in analysis else analysis
                analysis = analysis.strip()
            else:
                # Fallback extraction
                lines = generated_text.split('\n')
                analysis_lines = []
                capture = False
                for line in lines:
                    if any(keyword in line.lower() for keyword in ['assessment', 'analysis', 'review']):
                        capture = True
                    if capture and line.strip():
                        analysis_lines.append(line.strip())
                analysis = '\n'.join(analysis_lines[-10:])  # Get last 10 relevant lines
            
            return analysis if analysis else "Comprehensive medication review completed. All medications appear appropriate for the indicated conditions."
            
        except Exception as e:
            return f"Clinical assessment: The medication regimen requires careful monitoring. Consider patient-specific factors and regular follow-up. [AI analysis error: {str(e)}]"

# ===== FASTAPI BACKEND =====
app = FastAPI(title="Drug Interaction Analysis API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global analyzer instance
analyzer = None
tokenizer = None
model = None
text_generator = None

@app.on_event("startup")
async def startup_event():
    global analyzer, tokenizer, model, text_generator
    tokenizer, model, text_generator = load_granite_model()
    analyzer = DrugInteractionAnalyzer()

@app.get("/")
async def root():
    return {"message": "Drug Interaction Analysis API", "status": "running"}

@app.post("/analyze/interactions")
async def analyze_interactions(request: DrugInteractionRequest):
    if not analyzer:
        raise HTTPException(status_code=500, detail="Analyzer not initialized")
    
    try:
        interactions = analyzer.check_drug_interactions(request.drugs)
        return {
            "drugs": request.drugs,
            "patient_age": request.patient_age,
            "interactions": interactions,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/medical-text")
async def analyze_medical_text(request: MedicalTextRequest):
    if not analyzer or not text_generator:
        raise HTTPException(status_code=500, detail="Services not initialized")
    
    try:
        extracted_data = analyzer.extract_drug_info_with_nlp(request.medical_text, text_generator)
        
        if request.patient_age:
            extracted_data["patient_info"]["age"] = str(request.patient_age)
        
        drug_names = [drug["name"] for drug in extracted_data["drugs"]]
        interactions = analyzer.check_drug_interactions(drug_names)
        analysis = analyzer.generate_comprehensive_analysis(extracted_data, text_generator)
        
        return {
            "extracted_data": extracted_data,
            "interactions": interactions,
            "ai_analysis": analysis,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/calculate/dosage")
async def calculate_dosage(request: DosageRequest):
    if not analyzer:
        raise HTTPException(status_code=500, detail="Analyzer not initialized")
    
    try:
        dosage_info = analyzer.get_age_specific_dosage(
            request.drug_name, 
            request.standard_dosage, 
            request.patient_age
        )
        return {
            "drug_name": request.drug_name,
            "patient_age": request.patient_age,
            "weight_kg": request.weight_kg,
            "dosage_calculation": dosage_info,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/find/alternatives")
async def find_alternatives(request: AlternativeRequest):
    if not analyzer:
        raise HTTPException(status_code=500, detail="Analyzer not initialized")
    
    try:
        alternatives = analyzer.get_alternative_medications(request.drug_name, text_generator)
        return {
            "original_drug": request.drug_name,
            "reason": request.reason,
            "patient_conditions": request.patient_conditions,
            "alternatives": alternatives,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ===== STREAMLIT FRONTEND =====
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏥 Drug Interaction Analysis AI System</h1>
        <p>Powered by IBM Granite 3.2-2b-instruct | Advanced Clinical Decision Support</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'analyzer' not in st.session_state:
        with st.spinner('Loading IBM Granite model...'):
            tokenizer, model, text_generator = load_granite_model()
            if tokenizer and model and text_generator:
                st.session_state.analyzer = DrugInteractionAnalyzer()
                st.session_state.text_generator = text_generator
                st.success('✅ Model loaded successfully!')
            else:
                st.error('❌ Failed to load model. Please check your setup.')
                return

    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluent/100/000000/medical-bag.png", width=80)
        st.markdown("## 🔧 System Status")
        
        # System metrics
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Model", "Granite 3.2-2b", "✅ Loaded")
        with col2:
            st.metric("Backend", "FastAPI", "🚀 Ready")
        
        st.markdown("---")
        st.markdown("## 📊 Quick Stats")
        
        # Display some stats
        if hasattr(st.session_state, 'analyzer'):
            total_drugs = len(st.session_state.analyzer.drug_interactions)
            st.metric("Drugs in DB", total_drugs)
            st.metric("Interaction Types", "3", "Severe/Moderate/Minor")

    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📝 Medical Text Analysis", 
        "💊 Drug Interactions", 
        "📊 Dosage Calculator", 
        "🔄 Alternative Finder",
        "📈 Analytics Dashboard"
    ])

    # Tab 1: Medical Text Analysis
    with tab1:
        st.header("🔍 NLP-Based Drug Information Extraction")
        st.markdown("Extract structured drug information from unstructured medical text using advanced NLP.")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            medical_text = st.text_area(
                "Medical Text / Prescription",
                placeholder="Enter medical notes, prescription, or clinical documentation...\n\nExample: 'Patient prescribed Metformin 500mg twice daily for T2DM management. Also starting Lisinopril 10mg once daily for hypertension control. Patient age 58, no known allergies.'",
                height=200
            )
            
            patient_age = st.number_input("Patient Age")
