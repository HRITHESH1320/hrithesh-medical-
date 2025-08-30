# Drug Interaction Analysis AI using IBM Granite 3.2 2B
# Google Colab Implementation with Gradio Interface

# Install required packages
!pip install transformers torch gradio pandas requests beautifulsoup4 scikit-learn numpy accelerate

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import gradio as gr
import pandas as pd
import json
import re
import requests
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class DrugInteractionAI:
    def __init__(self):
        """Initialize the Drug Interaction AI system"""
        print("🚀 Initializing Drug Interaction AI System...")
        self.setup_model()
        self.load_drug_databases()
        print("✅ System initialized successfully!")
    
    def setup_model(self):
        """Setup IBM Granite model for NLP tasks"""
        print("📦 Loading IBM Granite 3.2 2B model...")
        model_name = "ibm-granite/granite-3.2-2b-instruct"
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True
            )
            
            # Create text generation pipeline
            self.nlp_pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_new_tokens=512,
                temperature=0.3,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            print("✅ Model loaded successfully!")
            
        except Exception as e:
            print(f"⚠️  Error loading model: {e}")
            print("Using fallback text generation...")
            self.model = None
            self.tokenizer = None
            self.nlp_pipeline = None
    
    def load_drug_databases(self):
        """Load and setup drug interaction databases"""
        print("📊 Setting up drug databases...")
        
        # Sample drug interaction database
        self.drug_interactions = {
            'warfarin': {
                'dangerous_with': ['aspirin', 'ibuprofen', 'naproxen', 'diclofenac'],
                'mechanism': 'Increased bleeding risk',
                'severity': 'High'
            },
            'metformin': {
                'dangerous_with': ['contrast_dye', 'alcohol'],
                'mechanism': 'Lactic acidosis risk',
                'severity': 'High'
            },
            'lisinopril': {
                'dangerous_with': ['potassium_supplements', 'spironolactone'],
                'mechanism': 'Hyperkalemia risk',
                'severity': 'Medium'
            },
            'simvastatin': {
                'dangerous_with': ['gemfibrozil', 'niacin', 'cyclosporine'],
                'mechanism': 'Rhabdomyolysis risk',
                'severity': 'High'
            },
            'digoxin': {
                'dangerous_with': ['amiodarone', 'verapamil', 'quinidine'],
                'mechanism': 'Digoxin toxicity',
                'severity': 'High'
            }
        }
        
        # Age-specific dosage recommendations
        self.age_dosage_guidelines = {
            'pediatric': {'age_range': (0, 12), 'factor': 0.5},
            'adolescent': {'age_range': (13, 17), 'factor': 0.75},
            'adult': {'age_range': (18, 64), 'factor': 1.0},
            'elderly': {'age_range': (65, 100), 'factor': 0.8}
        }
        
        # Drug alternatives database
        self.drug_alternatives = {
            'aspirin': ['acetaminophen', 'ibuprofen (with monitoring)'],
            'ibuprofen': ['acetaminophen', 'naproxen', 'diclofenac'],
            'warfarin': ['apixaban', 'rivaroxaban', 'dabigatran'],
            'metformin': ['glipizide', 'glyburide', 'pioglitazone'],
            'lisinopril': ['losartan', 'valsartan', 'candesartan']
        }
        
        # Common drug dosages (mg)
        self.standard_dosages = {
            'aspirin': {'adult': 325, 'elderly': 81, 'pediatric': 80},
            'metformin': {'adult': 500, 'elderly': 500, 'pediatric': 500},
            'lisinopril': {'adult': 10, 'elderly': 5, 'pediatric': 2.5},
            'ibuprofen': {'adult': 400, 'elderly': 200, 'pediatric': 100}
        }
    
    def extract_drug_info_with_nlp(self, text: str) -> Dict:
        """Extract drug information using IBM Granite NLP model"""
        if not self.nlp_pipeline:
            return self._fallback_drug_extraction(text)
        
        prompt = f"""
        Extract drug information from the following medical text. Provide the response in JSON format with keys: drug_name, dosage, frequency, route.
        
        Text: {text}
        
        JSON Response:
        """
        
        try:
            response = self.nlp_pipeline(prompt, max_new_tokens=200, temperature=0.1)[0]['generated_text']
            # Extract JSON from response
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                drug_info = json.loads(response[json_start:json_end])
                return drug_info
            else:
                return self._fallback_drug_extraction(text)
                
        except Exception as e:
            print(f"NLP extraction failed: {e}")
            return self._fallback_drug_extraction(text)
    
    def _fallback_drug_extraction(self, text: str) -> Dict:
        """Fallback drug extraction using regex patterns"""
        drug_patterns = {
            'aspirin': r'\b(aspirin|acetylsalicylic acid)\b',
            'metformin': r'\bmetformin\b',
            'lisinopril': r'\blisinopril\b',
            'warfarin': r'\bwarfarin\b',
            'ibuprofen': r'\bibuprofen\b'
        }
        
        dosage_pattern = r'(\d+(?:\.\d+)?)\s*(mg|g|ml)'
        frequency_pattern = r'(once|twice|three times|daily|bid|tid|qid)'
        
        extracted = {
            'drug_name': None,
            'dosage': None,
            'frequency': None,
            'route': 'oral'
        }
        
        text_lower = text.lower()
        
        # Extract drug name
        for drug, pattern in drug_patterns.items():
            if re.search(pattern, text_lower):
                extracted['drug_name'] = drug
                break
        
        # Extract dosage
        dosage_match = re.search(dosage_pattern, text_lower)
        if dosage_match:
            extracted['dosage'] = f"{dosage_match.group(1)} {dosage_match.group(2)}"
        
        # Extract frequency
        freq_match = re.search(frequency_pattern, text_lower)
        if freq_match:
            extracted['frequency'] = freq_match.group(1)
        
        return extracted
    
    def check_drug_interactions(self, drugs: List[str]) -> Dict:
        """Check for dangerous drug interactions"""
        interactions_found = []
        severity_levels = []
        
        for i, drug1 in enumerate(drugs):
            for j, drug2 in enumerate(drugs[i+1:], i+1):
                drug1_clean = drug1.lower().strip()
                drug2_clean = drug2.lower().strip()
                
                if drug1_clean in self.drug_interactions:
                    if drug2_clean in self.drug_interactions[drug1_clean]['dangerous_with']:
                        interaction = {
                            'drug1': drug1,
                            'drug2': drug2,
                            'mechanism': self.drug_interactions[drug1_clean]['mechanism'],
                            'severity': self.drug_interactions[drug1_clean]['severity']
                        }
                        interactions_found.append(interaction)
                        severity_levels.append(interaction['severity'])
        
        overall_risk = 'Low'
        if 'High' in severity_levels:
            overall_risk = 'High'
        elif 'Medium' in severity_levels:
            overall_risk = 'Medium'
        
        return {
            'interactions': interactions_found,
            'overall_risk': overall_risk,
            'safe': len(interactions_found) == 0
        }
    
    def get_age_appropriate_dosage(self, drug_name: str, age: int, standard_dose: float = None) -> Dict:
        """Calculate age-appropriate dosage"""
        drug_clean = drug_name.lower().strip()
        
        # Determine age group
        age_group = 'adult'
        adjustment_factor = 1.0
        
        for group, info in self.age_dosage_guidelines.items():
            if info['age_range'][0] <= age <= info['age_range'][1]:
                age_group = group
                adjustment_factor = info['factor']
                break
        
        # Get standard dosage or use provided dose
        if drug_clean in self.standard_dosages and age_group in self.standard_dosages[drug_clean]:
            recommended_dose = self.standard_dosages[drug_clean][age_group]
        elif standard_dose:
            recommended_dose = standard_dose * adjustment_factor
        else:
            recommended_dose = None
        
        return {
            'age_group': age_group,
            'recommended_dosage': recommended_dose,
            'adjustment_factor': adjustment_factor,
            'warnings': self._get_age_warnings(age_group, drug_name)
        }
    
    def _get_age_warnings(self, age_group: str, drug_name: str) -> List[str]:
        """Get age-specific warnings"""
        warnings = []
        
        if age_group == 'pediatric':
            warnings.append("⚠️ Pediatric dosing requires careful monitoring")
            warnings.append("👨‍⚕️ Consult pediatrician before administration")
        elif age_group == 'elderly':
            warnings.append("⚠️ Elderly patients may need reduced dosing")
            warnings.append("🔍 Monitor for increased side effects")
        
        return warnings
    
    def suggest_alternatives(self, problematic_drugs: List[str], age: int) -> Dict:
        """Suggest alternative medications"""
        alternatives = {}
        
        for drug in problematic_drugs:
            drug_clean = drug.lower().strip()
            if drug_clean in self.drug_alternatives:
                alts = self.drug_alternatives[drug_clean].copy()
                
                # Filter alternatives based on age
                if age < 18:
                    alts = [alt for alt in alts if 'aspirin' not in alt.lower()]
                
                alternatives[drug] = {
                    'alternatives': alts,
                    'reason': 'Safer options available',
                    'consultation_needed': True
                }
        
        return alternatives
    
    def generate_ai_analysis(self, drugs: List[str], age: int, interactions: Dict) -> str:
        """Generate AI-powered analysis using Granite model"""
        if not self.nlp_pipeline:
            return self._generate_fallback_analysis(drugs, age, interactions)
        
        prompt = f"""
        As a medical AI assistant, analyze the following drug combination for a {age}-year-old patient:
        
        Drugs: {', '.join(drugs)}
        Interactions found: {len(interactions['interactions'])}
        Risk level: {interactions['overall_risk']}
        
        Provide a brief, professional medical analysis focusing on:
        1. Safety assessment
        2. Key considerations for this age group
        3. Monitoring recommendations
        
        Analysis:
        """
        
        try:
            response = self.nlp_pipeline(prompt, max_new_tokens=300, temperature=0.3)[0]['generated_text']
            # Extract only the analysis part
            analysis_start = response.find("Analysis:")
            if analysis_start != -1:
                analysis = response[analysis_start + len("Analysis:"):].strip()
                return analysis
            return response.split("Analysis:")[-1].strip() if "Analysis:" in response else response
            
        except Exception as e:
            print(f"AI analysis failed: {e}")
            return self._generate_fallback_analysis(drugs, age, interactions)
    
    def _generate_fallback_analysis(self, drugs: List[str], age: int, interactions: Dict) -> str:
        """Generate fallback analysis when AI model is unavailable"""
        risk_level = interactions['overall_risk']
        
        if risk_level == 'High':
            return f"⚠️ HIGH RISK: The combination of {', '.join(drugs)} shows significant interaction potential for a {age}-year-old patient. Immediate medical consultation recommended before proceeding with this regimen."
        elif risk_level == 'Medium':
            return f"⚡ MODERATE RISK: Some interactions detected between {', '.join(drugs)}. Close monitoring and possible dose adjustments may be needed for this {age}-year-old patient."
        else:
            return f"✅ LOW RISK: The drug combination appears relatively safe for a {age}-year-old patient. Standard monitoring protocols should be followed."

# Initialize the AI system
drug_ai = DrugInteractionAI()

def analyze_drug_combination(drug_list_text: str, patient_age: int, medical_text: str = "") -> Tuple[str, str, str, str]:
    """Main function to analyze drug combinations"""
    
    if not drug_list_text.strip():
        return "❌ Please enter at least one drug name", "", "", ""
    
    # Parse drug list
    drugs = [drug.strip() for drug in drug_list_text.split(',') if drug.strip()]
    
    if len(drugs) == 0:
        return "❌ No valid drugs found", "", "", ""
    
    # Extract additional drug info from medical text if provided
    if medical_text.strip():
        extracted_info = drug_ai.extract_drug_info_with_nlp(medical_text)
        if extracted_info.get('drug_name'):
            drugs.append(extracted_info['drug_name'])
    
    # Remove duplicates while preserving order
    drugs = list(dict.fromkeys(drugs))
    
    # Check interactions
    interactions = drug_ai.check_drug_interactions(drugs)
    
    # Generate interaction report
    interaction_report = "🔍 **DRUG INTERACTION ANALYSIS**\n\n"
    interaction_report += f"**Drugs Analyzed:** {', '.join(drugs)}\n"
    interaction_report += f"**Patient Age:** {patient_age} years\n"
    interaction_report += f"**Overall Risk Level:** {interactions['overall_risk']}\n\n"
    
    if interactions['interactions']:
        interaction_report += "**⚠️ INTERACTIONS DETECTED:**\n"
        for interaction in interactions['interactions']:
            interaction_report += f"- **{interaction['drug1']} + {interaction['drug2']}**\n"
            interaction_report += f"  - Mechanism: {interaction['mechanism']}\n"
            interaction_report += f"  - Severity: {interaction['severity']}\n\n"
    else:
        interaction_report += "✅ **NO DANGEROUS INTERACTIONS DETECTED**\n\n"
    
    # Get dosage recommendations
    dosage_report = "💊 **DOSAGE RECOMMENDATIONS**\n\n"
    problematic_drugs = []
    
    for drug in drugs:
        dosage_info = drug_ai.get_age_appropriate_dosage(drug, patient_age)
        dosage_report += f"**{drug.title()}:**\n"
        dosage_report += f"- Age Group: {dosage_info['age_group'].title()}\n"
        
        if dosage_info['recommended_dosage']:
            dosage_report += f"- Recommended Dose: {dosage_info['recommended_dosage']} mg\n"
        else:
            dosage_report += f"- Dose: Consult prescribing information\n"
        
        if dosage_info['warnings']:
            for warning in dosage_info['warnings']:
                dosage_report += f"- {warning}\n"
        
        dosage_report += "\n"
        
        # Collect problematic drugs for alternatives
        if interactions['overall_risk'] in ['High', 'Medium']:
            for interaction in interactions['interactions']:
                if drug in [interaction['drug1'], interaction['drug2']]:
                    problematic_drugs.append(drug)
    
    # Generate alternatives
    alternatives_report = ""
    if problematic_drugs:
        alternatives = drug_ai.suggest_alternatives(list(set(problematic_drugs)), patient_age)
        if alternatives:
            alternatives_report = "🔄 **ALTERNATIVE MEDICATIONS**\n\n"
            for drug, alt_info in alternatives.items():
                alternatives_report += f"**Instead of {drug.title()}:**\n"
                for alt in alt_info['alternatives']:
                    alternatives_report += f"- {alt.title()}\n"
                alternatives_report += f"- Reason: {alt_info['reason']}\n"
                if alt_info['consultation_needed']:
                    alternatives_report += "- ⚠️ Medical consultation required\n"
                alternatives_report += "\n"
    
    # Generate AI analysis
    ai_analysis = drug_ai.generate_ai_analysis(drugs, patient_age, interactions)
    ai_report = "🤖 **AI-POWERED ANALYSIS**\n\n" + ai_analysis
    
    return interaction_report, dosage_report, alternatives_report, ai_report

def extract_drug_info_interface(medical_text: str) -> str:
    """Interface function for drug information extraction"""
    if not medical_text.strip():
        return "Please enter medical text to extract drug information."
    
    extracted = drug_ai.extract_drug_info_with_nlp(medical_text)
    
    result = "📋 **EXTRACTED DRUG INFORMATION**\n\n"
    
    for key, value in extracted.items():
        if value:
            result += f"**{key.replace('_', ' ').title()}:** {value}\n"
    
    if not any(extracted.values()):
        result += "No specific drug information could be extracted from the provided text."
    
    return result

def create_sample_data():
    """Create sample medical scenarios for testing"""
    samples = [
        "Patient prescribed aspirin 325mg daily and warfarin 5mg daily for cardiovascular protection",
        "85-year-old patient on metformin 500mg twice daily and lisinopril 10mg once daily",
        "Pediatric patient (8 years) prescribed ibuprofen 100mg every 6 hours for fever",
        "Adult patient taking simvastatin 40mg daily with newly prescribed gemfibrozil"
    ]
    return samples

# Create Gradio interface
def create_gradio_interface():
    """Create the Gradio web interface"""
    
    with gr.Blocks(
        title="Drug Interaction Analysis AI",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .header {
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        """
    ) as demo:
        
        gr.HTML("""
        <div class="header">
            <h1>🏥 Drug Interaction Analysis AI</h1>
            <p>Powered by IBM Granite 3.2 2B | Advanced NLP for Drug Safety</p>
        </div>
        """)
        
        with gr.Tab("🔍 Drug Interaction Checker"):
            with gr.Row():
                with gr.Column(scale=1):
                    drug_input = gr.Textbox(
                        label="💊 Enter Drugs (comma-separated)",
                        placeholder="e.g., aspirin, warfarin, metformin",
                        lines=3
                    )
                    age_input = gr.Number(
                        label="👤 Patient Age",
                        value=35,
                        minimum=0,
                        maximum=120
                    )
                    
                    analyze_btn = gr.Button("🔍 Analyze Drug Combination", variant="primary")
                
                with gr.Column(scale=2):
                    interaction_output = gr.Markdown(label="Drug Interactions")
                    dosage_output = gr.Markdown(label="Dosage Recommendations")
            
            with gr.Row():
                alternatives_output = gr.Markdown(label="Alternative Medications")
                ai_analysis_output = gr.Markdown(label="AI Analysis")
        
        with gr.Tab("📝 NLP Drug Extraction"):
            with gr.Row():
                with gr.Column():
                    medical_text_input = gr.Textbox(
                        label="📄 Medical Text",
                        placeholder="Enter medical notes, prescriptions, or clinical text...",
                        lines=5
                    )
                    extract_btn = gr.Button("🔍 Extract Drug Information", variant="primary")
                
                with gr.Column():
                    extraction_output = gr.Markdown(label="Extracted Information")
        
        with gr.Tab("📊 Sample Cases"):
            gr.Markdown("""
            ## 🧪 Test Cases for Drug Interaction Analysis
            
            Try these sample scenarios to test the system:
            """)
            
            samples = create_sample_data()
            for i, sample in enumerate(samples, 1):
                gr.Markdown(f"**Case {i}:** {sample}")
            
            gr.Markdown("""
            ### 🎯 How to Use:
            1. **Drug Interaction Checker**: Enter multiple drugs separated by commas and patient age
            2. **NLP Extraction**: Paste medical text to automatically extract drug information
            3. The system will analyze interactions, suggest dosages, and recommend alternatives
            
            ### ⚠️ Important Disclaimer:
            This is an AI-powered tool for educational and research purposes. Always consult healthcare professionals for actual medical decisions.
            """)
        
        # Connect functions to interface
        analyze_btn.click(
            fn=analyze_drug_combination,
            inputs=[drug_input, age_input, gr.Textbox(visible=False)],
            outputs=[interaction_output, dosage_output, alternatives_output, ai_analysis_output]
        )
        
        extract_btn.click(
            fn=extract_drug_info_interface,
            inputs=[medical_text_input],
            outputs=[extraction_output]
        )
    
    return demo

# Launch the application
if __name__ == "__main__":
    print("🚀 Starting Drug Interaction Analysis AI...")
    print("🔧 Setting up Gradio interface...")
    
    # Create and launch the Gradio app
    demo = create_gradio_interface()
    
    # Launch with public link for Colab
    demo.launch(
        share=True,  # Creates public link
        debug=True,
        show_api=False,
        server_name="0.0.0.0",
        server_port=7860
    )
    
    print("✅ Application launched successfully!")
    print("🌐 Access the public link above to use the application")

# Additional utility functions for extended functionality

class DrugDatabaseManager:
    """Manage external drug databases and APIs"""
    
    def __init__(self):
        self.fda_api_base = "https://api.fda.gov/drug/"
    
    def fetch_fda_drug_info(self, drug_name: str) -> Dict:
        """Fetch drug information from FDA API"""
        try:
            url = f"{self.fda_api_base}label.json?search=openfda.generic_name:{drug_name}&limit=1"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if 'results' in data and len(data['results']) > 0:
                    return data['results'][0]
            
            return {}
        except Exception as e:
            print(f"FDA API error: {e}")
            return {}
    
    def expand_drug_database(self):
        """Expand the drug interaction database with additional entries"""
        additional_interactions = {
            'acetaminophen': {
                'dangerous_with': ['alcohol', 'warfarin'],
                'mechanism': 'Hepatotoxicity and bleeding risk',
                'severity': 'Medium'
            },
            'amoxicillin': {
                'dangerous_with': ['methotrexate'],
                'mechanism': 'Increased methotrexate toxicity',
                'severity': 'Medium'
            },
            'prednisone': {
                'dangerous_with': ['nsaids', 'warfarin'],
                'mechanism': 'GI bleeding and anticoagulation',
                'severity': 'High'
            }
        }
        return additional_interactions

# Performance monitoring and logging
class SystemMonitor:
    """Monitor system performance and usage"""
    
    def __init__(self):
        self.analysis_count = 0
        self.interaction_alerts = 0
    
    def log_analysis(self, drugs: List[str], risk_level: str):
        """Log analysis for monitoring"""
        self.analysis_count += 1
        if risk_level in ['High', 'Medium']:
            self.interaction_alerts += 1
        
        print(f"📊 Analysis #{self.analysis_count} | Risk: {risk_level} | Drugs: {len(drugs)}")
    
    def get_stats(self) -> Dict:
        """Get usage statistics"""
        return {
            'total_analyses': self.analysis_count,
            'interaction_alerts': self.interaction_alerts,
            'alert_rate': self.interaction_alerts / max(self.analysis_count, 1) * 100
        }

# Create monitor instance
monitor = SystemMonitor()

print("""
🎉 Drug Interaction Analysis AI Setup Complete!

🔧 Features Available:
✅ IBM Granite 3.2 2B NLP Model Integration
✅ Drug Interaction Detection
✅ Age-Specific Dosage Recommendations  
✅ Alternative Medication Suggestions
✅ NLP-Based Drug Information Extraction
✅ User-Friendly Gradio Interface

🚀 To start the application, run all cells in this notebook!
📱 The app will generate a public link for easy access.

⚠️  Medical Disclaimer: This tool is for educational purposes only. 
    Always consult healthcare professionals for medical decisions.
""")

# Extended functionality for research and development

def advanced_drug_analysis(drug_name: str) -> str:
    """Perform advanced analysis on a single drug"""
    prompt = f"""
    Provide a comprehensive medical analysis of {drug_name} including:
    1. Mechanism of action
    2. Common side effects
    3. Contraindications
    4. Drug interactions
    5. Special populations considerations
    
    Analysis for {drug_name}:
    """
    
    if drug_ai.nlp_pipeline:
        try:
            response = drug_ai.nlp_pipeline(prompt, max_new_tokens=400)[0]['generated_text']
            return response.split(f"Analysis for {drug_name}:")[-1].strip()
        except:
            pass
    
    return f"Detailed analysis for {drug_name} - consult medical references for comprehensive information."

def batch_drug_screening(drug_list: List[str], ages: List[int]) -> pd.DataFrame:
    """Perform batch analysis for multiple patients"""
    results = []
    
    for age in ages:
        interactions = drug_ai.check_drug_interactions(drug_list)
        
        result = {
            'age': age,
            'risk_level': interactions['overall_risk'],
            'interactions_count': len(interactions['interactions']),
            'safe': interactions['safe']
        }
        results.append(result)
    
    return pd.DataFrame(results)

# Export functionality for results
def export_analysis_results(drugs: List[str], age: int, analysis_results: Dict) -> str:
    """Export analysis results to structured format"""
    export_data = {
        'timestamp': pd.Timestamp.now().isoformat(),
        'patient_age': age,
        'drugs_analyzed': drugs,
        'interaction_analysis': analysis_results,
        'system_version': 'Drug Interaction AI v1.0',
        'model_used': 'IBM Granite 3.2 2B'
    }
    
    return json.dumps(export_data, indent=2)

print("🎯 All components loaded successfully!")
print("📍 Ready to launch - execute the cells to start the application!")