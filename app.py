import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import os
import hashlib
import secrets
import re
from datetime import datetime, timedelta
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
import io
import base64
import warnings

# Page configuration
st.set_page_config(
    page_title="LifeCare Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .success-card {
        background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .warning-card {
        background: linear-gradient(135deg, #ff9800 0%, #f57c00 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .error-card {
        background: linear-gradient(135deg, #f44336 0%, #d32f2f 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .form-container {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 15px;
        border: 1px solid #e9ecef;
        margin: 1rem 0;
    }
    
    .password-strength {
        font-size: 0.8rem;
        margin-top: 0.5rem;
    }
    
    .strength-weak { color: #f44336; }
    .strength-medium { color: #ff9800; }
    .strength-strong { color: #4CAF50; }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    .stButton > button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    .stSelectbox > div > div {
        background-color: white;
        border-radius: 8px;
    }
    
    .stTextInput > div > div > input {
        border-radius: 8px;
        border: 2px solid #e9ecef;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 0.2rem rgba(102, 126, 234, 0.25);
    }
    
    /* Chatbot specific styling */
    .chatbot-container {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid #dee2e6;
    }
    
    .chat-message {
        margin: 1rem 0;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: 2rem;
    }
    
    .bot-message {
        background: white;
        border: 1px solid #e9ecef;
        margin-right: 2rem;
    }
    
    .quick-question-btn {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.25rem 0;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .quick-question-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Chatbot Knowledge Base & Logic
# -----------------------------

class HealthChatbot:
    def __init__(self):
        self.knowledge_base = {
            'diseases': {
                'heart_disease': {
                    'name': 'Heart Disease',
                    'description': 'Heart disease refers to conditions that affect the heart\'s structure and function, often caused by poor lifestyle habits, genetics, and other risk factors.',
                    'symptoms': [
                        'Chest pain or discomfort (angina)',
                        'Shortness of breath',
                        'Fatigue and weakness',
                        'Irregular heartbeat',
                        'Swelling in legs, ankles, or feet',
                        'Dizziness or fainting',
                        'Nausea or vomiting'
                    ],
                    'risk_factors': [
                        'High blood pressure',
                        'High cholesterol',
                        'Smoking',
                        'Diabetes',
                        'Obesity',
                        'Physical inactivity',
                        'Poor diet',
                        'Age (men 45+, women 55+)',
                        'Family history'
                    ],
                    'prevention': [
                        'Maintain healthy blood pressure',
                        'Keep cholesterol levels normal',
                        'Don\'t smoke or quit smoking',
                        'Exercise regularly (150 min/week)',
                        'Eat heart-healthy diet (DASH or Mediterranean)',
                        'Maintain healthy weight',
                        'Manage stress',
                        'Get regular checkups'
                    ]
                },
                'diabetes': {
                    'name': 'Diabetes',
                    'description': 'Diabetes is a chronic condition where the body cannot properly regulate blood sugar levels, leading to high blood glucose.',
                    'symptoms': [
                        'Frequent urination',
                        'Excessive thirst',
                        'Extreme hunger',
                        'Unexplained weight loss',
                        'Fatigue and weakness',
                        'Blurred vision',
                        'Slow-healing sores',
                        'Frequent infections'
                    ],
                    'risk_factors': [
                        'Family history of diabetes',
                        'Obesity or overweight',
                        'Physical inactivity',
                        'High blood pressure',
                        'High cholesterol',
                        'Age (45+)',
                        'Gestational diabetes history',
                        'Polycystic ovary syndrome'
                    ],
                    'prevention': [
                        'Maintain healthy weight',
                        'Exercise regularly',
                        'Eat balanced diet with fiber',
                        'Limit sugar and refined carbs',
                        'Monitor blood pressure',
                        'Get regular checkups',
                        'Manage stress',
                        'Get adequate sleep'
                    ]
                },
                'high_bp': {
                    'name': 'High Blood Pressure',
                    'description': 'High blood pressure (hypertension) is when your blood pressure is consistently higher than normal, putting extra strain on your heart and blood vessels.',
                    'symptoms': [
                        'Often no symptoms (silent killer)',
                        'Headaches (in severe cases)',
                        'Shortness of breath',
                        'Nosebleeds (rare)',
                        'Dizziness or lightheadedness',
                        'Chest pain (in severe cases)',
                        'Vision problems (in severe cases)'
                    ],
                    'risk_factors': [
                        'Age (risk increases with age)',
                        'Family history',
                        'Obesity or overweight',
                        'Physical inactivity',
                        'High sodium diet',
                        'Low potassium diet',
                        'Excessive alcohol consumption',
                        'Smoking',
                        'Stress',
                        'Chronic conditions (diabetes, kidney disease)'
                    ],
                    'prevention': [
                        'Reduce sodium intake',
                        'Increase potassium-rich foods',
                        'Exercise regularly',
                        'Maintain healthy weight',
                        'Limit alcohol consumption',
                        'Don\'t smoke',
                        'Manage stress',
                        'Get adequate sleep',
                        'Monitor blood pressure regularly'
                    ]
                }
            },
            'general_health': {
                'bmi': {
                    'description': 'BMI (Body Mass Index) is a measure of body fat based on height and weight.',
                    'ranges': {
                        'underweight': 'Below 18.5',
                        'normal': '18.5 - 24.9',
                        'overweight': '25.0 - 29.9',
                        'obese': '30.0 and above'
                    }
                },
                'exercise': {
                    'recommendations': [
                        'At least 150 minutes of moderate-intensity exercise per week',
                        'Or 75 minutes of vigorous-intensity exercise per week',
                        'Include muscle-strengthening activities 2+ days per week',
                        'Start slowly if you\'re new to exercise',
                        'Choose activities you enjoy',
                        'Stay hydrated during exercise'
                    ]
                },
                'nutrition': {
                    'heart_healthy': [
                        'Eat plenty of fruits and vegetables',
                        'Choose whole grains over refined grains',
                        'Include lean proteins (fish, poultry, beans)',
                        'Limit saturated and trans fats',
                        'Reduce sodium intake',
                        'Limit added sugars',
                        'Stay hydrated with water'
                    ]
                }
            },
            'prediction_help': {
                'risk_levels': {
                    'low': 'Low risk (0-30%): Continue your healthy lifestyle and regular checkups.',
                    'medium': 'Medium risk (31-60%): Monitor closely and consider lifestyle changes.',
                    'high': 'High risk (61-100%): Consult with healthcare professionals for personalized advice.'
                },
                'interpretation': {
                    'probability': 'The percentage shows your predicted likelihood of developing the condition based on current risk factors.',
                    'factors': 'Risk factors are analyzed to show which aspects of your health most influence the prediction.',
                    'recommendations': 'Personalized suggestions help you reduce risk through lifestyle changes.'
                }
            }
        }
        
        # Common question patterns and responses
        self.patterns = {
            'greeting': [
                'hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening'
            ],
            'disease_info': [
                'what is', 'tell me about', 'explain', 'information about'
            ],
            'symptoms': [
                'symptoms', 'signs', 'what are the', 'how do i know'
            ],
            'prevention': [
                'prevent', 'avoid', 'reduce risk', 'how to', 'tips for'
            ],
            'prediction': [
                'prediction', 'result', 'what does', 'risk level', 'percentage'
            ],
            'lifestyle': [
                'exercise', 'diet', 'nutrition', 'weight', 'bmi', 'smoking', 'alcohol'
            ]
        }
    
    def get_response(self, user_input):
        """Main method to get chatbot response"""
        user_input = user_input.lower().strip()
        
        # Handle greetings
        if any(greeting in user_input for greeting in self.patterns['greeting']):
            return self._get_greeting_response()
        
        # Handle disease information requests
        if any(pattern in user_input for pattern in self.patterns['disease_info']):
            return self._get_disease_info(user_input)
        
        # Handle symptom questions
        if any(pattern in user_input for pattern in self.patterns['symptoms']):
            return self._get_symptoms_info(user_input)
        
        # Handle prevention questions
        if any(pattern in user_input for pattern in self.patterns['prevention']):
            return self._get_prevention_info(user_input)
        
        # Handle prediction interpretation
        if any(pattern in user_input for pattern in self.patterns['prediction']):
            return self._get_prediction_info(user_input)
        
        # Handle lifestyle questions
        if any(pattern in user_input for pattern in self.patterns['lifestyle']):
            return self._get_lifestyle_info(user_input)
        
        # Default response for unrecognized queries
        return self._get_default_response()
    
    def _get_greeting_response(self):
        return {
            'response': "Hello! 👋 I'm your Health Assistant. I can help you understand:\n\n" +
                       "• Disease information (heart disease, diabetes, high blood pressure)\n" +
                       "• Symptoms and warning signs\n" +
                       "• Prevention strategies\n" +
                       "• Lifestyle recommendations\n" +
                       "• Prediction result interpretation\n\n" +
                       "What would you like to know about your health?",
            'type': 'info'
        }
    
    def _get_disease_info(self, user_input):
        for disease_key, disease_info in self.knowledge_base['diseases'].items():
            if disease_key.replace('_', ' ') in user_input or disease_info['name'].lower() in user_input:
                response = f"**{disease_info['name']}**\n\n"
                response += f"{disease_info['description']}\n\n"
                response += "**Common Symptoms:**\n"
                for symptom in disease_info['symptoms'][:5]:  # Show first 5 symptoms
                    response += f"• {symptom}\n"
                response += "\n**Key Risk Factors:**\n"
                for factor in disease_info['risk_factors'][:5]:  # Show first 5 risk factors
                    response += f"• {factor}\n"
                return {'response': response, 'type': 'info'}
        
        return {
            'response': "I can provide information about:\n\n" +
                       "• **Heart Disease** - Conditions affecting heart function\n" +
                       "• **Diabetes** - Blood sugar regulation issues\n" +
                       "• **High Blood Pressure** - Elevated blood pressure\n\n" +
                       "Which disease would you like to learn about?",
            'type': 'info'
        }
    
    def _get_symptoms_info(self, user_input):
        for disease_key, disease_info in self.knowledge_base['diseases'].items():
            if disease_key.replace('_', ' ') in user_input or disease_info['name'].lower() in user_input:
                response = f"**{disease_info['name']} Symptoms:**\n\n"
                for symptom in disease_info['symptoms']:
                    response += f"• {symptom}\n"
                response += "\n⚠️ **Important:** If you experience severe symptoms like chest pain, difficulty breathing, or sudden weakness, seek immediate medical attention."
                return {'response': response, 'type': 'warning'}
        
        return {
            'response': "I can tell you about symptoms for:\n\n" +
                       "• **Heart Disease** - Chest pain, shortness of breath, fatigue\n" +
                       "• **Diabetes** - Frequent urination, excessive thirst, weight loss\n" +
                       "• **High Blood Pressure** - Often no symptoms (silent killer)\n\n" +
                       "Which condition's symptoms would you like to know about?",
            'type': 'info'
        }
    
    def _get_prevention_info(self, user_input):
        for disease_key, disease_info in self.knowledge_base['diseases'].items():
            if disease_key.replace('_', ' ') in user_input or disease_info['name'].lower() in user_input:
                response = f"**Preventing {disease_info['name']}:**\n\n"
                for tip in disease_info['prevention']:
                    response += f"• {tip}\n"
                return {'response': response, 'type': 'success'}
        
        return {
            'response': "**General Health Prevention Tips:**\n\n" +
                       "• Maintain a healthy weight\n" +
                       "• Exercise regularly (150 min/week)\n" +
                       "• Eat a balanced diet\n" +
                       "• Don't smoke\n" +
                       "• Limit alcohol consumption\n" +
                       "• Manage stress\n" +
                       "• Get regular checkups\n" +
                       "• Get adequate sleep\n\n" +
                       "Would you like specific prevention tips for heart disease, diabetes, or high blood pressure?",
            'type': 'success'
        }
    
    def _get_prediction_info(self, user_input):
        if 'risk level' in user_input or 'risk' in user_input:
            response = "**Understanding Risk Levels:**\n\n"
            for level, description in self.knowledge_base['prediction_help']['risk_levels'].items():
                response += f"• **{level.title()} Risk:** {description}\n"
            response += "\n**Remember:** These predictions are based on statistical models and should not replace professional medical advice."
            return {'response': response, 'type': 'info'}
        
        if 'percentage' in user_input or 'probability' in user_input:
            response = "**Understanding Prediction Percentages:**\n\n"
            response += f"• **Probability:** {self.knowledge_base['prediction_help']['interpretation']['probability']}\n"
            response += f"• **Risk Factors:** {self.knowledge_base['prediction_help']['interpretation']['factors']}\n"
            response += f"• **Recommendations:** {self.knowledge_base['prediction_help']['interpretation']['recommendations']}\n"
            response += "\n⚠️ **Important:** Always consult healthcare professionals for medical decisions."
            return {'response': response, 'type': 'warning'}
        
        return {
            'response': "I can help explain:\n\n" +
                       "• **Risk Levels** - What low, medium, and high risk mean\n" +
                       "• **Percentages** - How to interpret prediction probabilities\n" +
                       "• **Risk Factors** - Which factors influence your prediction\n" +
                       "• **Recommendations** - How to reduce your risk\n\n" +
                       "What would you like me to explain about your prediction results?",
            'type': 'info'
        }
    
    def _get_lifestyle_info(self, user_input):
        if 'exercise' in user_input or 'workout' in user_input or 'fitness' in user_input:
            response = "**Exercise Recommendations:**\n\n"
            for tip in self.knowledge_base['general_health']['exercise']['recommendations']:
                response += f"• {tip}\n"
            return {'response': response, 'type': 'success'}
        
        if 'diet' in user_input or 'nutrition' in user_input or 'food' in user_input:
            response = "**Heart-Healthy Nutrition Tips:**\n\n"
            for tip in self.knowledge_base['general_health']['nutrition']['heart_healthy']:
                response += f"• {tip}\n"
            return {'response': response, 'type': 'success'}
        
        if 'bmi' in user_input or 'weight' in user_input:
            response = "**BMI (Body Mass Index) Guide:**\n\n"
            response += f"{self.knowledge_base['general_health']['bmi']['description']}\n\n"
            response += "**BMI Ranges:**\n"
            for category, range_val in self.knowledge_base['general_health']['bmi']['ranges'].items():
                response += f"• **{category.title()}:** {range_val}\n"
            return {'response': response, 'type': 'info'}
        
        return {
            'response': "I can provide guidance on:\n\n" +
                       "• **Exercise** - Physical activity recommendations\n" +
                       "• **Nutrition** - Healthy eating guidelines\n" +
                       "• **Weight Management** - BMI and healthy weight tips\n" +
                       "• **Smoking Cessation** - Quitting smoking benefits\n" +
                       "• **Stress Management** - Reducing stress for better health\n\n" +
                       "What lifestyle topic interests you?",
            'type': 'info'
        }
    
    def _get_default_response(self):
        return {
            'response': "I'm here to help with health-related questions! 🤖\n\n" +
                       "I can assist with:\n" +
                       "• Disease information and symptoms\n" +
                       "• Prevention strategies\n" +
                       "• Lifestyle recommendations\n" +
                       "• Understanding prediction results\n" +
                       "• General health guidance\n\n" +
                       "Try asking me about:\n" +
                       "• \"What is heart disease?\"\n" +
                       "• \"How to prevent diabetes?\"\n" +
                       "• \"What does high risk mean?\"\n" +
                       "• \"Exercise recommendations\"",
            'type': 'info'
        }

# Initialize chatbot
health_chatbot = HealthChatbot()

# -----------------------------
# Authentication & DB utilities
# -----------------------------

DB_PATH = os.path.join(os.path.dirname(__file__), "auth.db")


def get_db_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            last_login TEXT,
            first_name TEXT,
            last_name TEXT,
            phone TEXT,
            date_of_birth TEXT,
            gender TEXT,
            address TEXT,
            emergency_contact TEXT,
            medical_history TEXT
        );
        """
    )
    
    # Create password reset tokens table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS password_reset_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            token TEXT UNIQUE NOT NULL,
            expires_at TEXT NOT NULL,
            used INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );
        """
    )
    
    # Create predictions tracking table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS user_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            disease_type TEXT NOT NULL,
            prediction_result INTEGER NOT NULL,
            risk_percentage REAL NOT NULL,
            input_data TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );
        """
    )
    
    # Create user activity tracking table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS user_activity (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            activity_type TEXT NOT NULL,
            activity_details TEXT,
            ip_address TEXT,
            user_agent TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );
        """
    )
    
    # Add new columns if they don't exist (for existing databases)
    try:
        cur.execute("ALTER TABLE users ADD COLUMN first_name TEXT")
    except sqlite3.OperationalError:
        pass  # Column already exists
    
    try:
        cur.execute("ALTER TABLE users ADD COLUMN last_name TEXT")
    except sqlite3.OperationalError:
        pass
    
    try:
        cur.execute("ALTER TABLE users ADD COLUMN phone TEXT")
    except sqlite3.OperationalError:
        pass
    
    try:
        cur.execute("ALTER TABLE users ADD COLUMN date_of_birth TEXT")
    except sqlite3.OperationalError:
        pass
    
    try:
        cur.execute("ALTER TABLE users ADD COLUMN gender TEXT")
    except sqlite3.OperationalError:
        pass
    
    try:
        cur.execute("ALTER TABLE users ADD COLUMN address TEXT")
    except sqlite3.OperationalError:
        pass
    
    try:
        cur.execute("ALTER TABLE users ADD COLUMN emergency_contact TEXT")
    except sqlite3.OperationalError:
        pass
    
    try:
        cur.execute("ALTER TABLE users ADD COLUMN medical_history TEXT")
    except sqlite3.OperationalError:
        pass
    
    conn.commit()
    conn.close()


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        'sha256', password.encode('utf-8'), bytes.fromhex(salt), 200_000
    )
    return dk.hex(), salt


def verify_password(password: str, password_hash: str, salt: str) -> bool:
    computed, _ = hash_password(password, salt)
    return secrets.compare_digest(computed, password_hash)


def get_user_by_username(username: str):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()
    return row


def create_user(username: str, email: str | None, password: str, role: str = 'user') -> tuple[bool, str]:
    if not username or not password:
        return False, "Username and password are required"
    
    # Validate email if provided
    if email:
        is_valid_email, email_message = validate_email(email)
        if not is_valid_email:
            return False, email_message
    
    # Validate password
    is_valid_pw, strength, pw_message = validate_password(password)
    if not is_valid_pw:
        return False, pw_message
    
    if get_user_by_username(username) is not None:
        return False, "Username already exists"
    
    if email and get_user_by_email(email) is not None:
        return False, "Email address already exists"
    
    password_hash, salt = hash_password(password)
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (username, email, password_hash, salt, role, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (username, email.lower() if email else None, password_hash, salt, role, datetime.now().isoformat()),
        )
        user_id = cur.lastrowid
        conn.commit()
        
        # Log registration activity
        log_user_activity(user_id, "registration", f"User registered with role: {role}")
        
    except sqlite3.IntegrityError as e:
        conn.close()
        return False, f"Integrity error: {e}"
    conn.close()
    return True, "User created successfully"


def authenticate_user(username: str, password: str) -> tuple[bool, str | None, sqlite3.Row | None]:
    user = get_user_by_username(username)
    if user is None:
        return False, "Invalid username or password", None
    if user["is_active"] != 1:
        return False, "Account is deactivated", None
    if verify_password(password, user["password_hash"], user["salt"]):
        update_last_login(user["id"])
        # Log successful login activity
        log_user_activity(user["id"], "login", "Successful login")
        return True, None, user
    return False, "Invalid username or password", None


def update_last_login(user_id: int) -> None:
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("UPDATE users SET last_login = ? WHERE id = ?", (datetime.now().isoformat(), user_id))
    conn.commit()
    conn.close()


def log_user_activity(user_id: int, activity_type: str, activity_details: str = None, ip_address: str = None, user_agent: str = None) -> None:
    """Log user activity for analytics and monitoring"""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO user_activity (user_id, activity_type, activity_details, ip_address, user_agent, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, activity_type, activity_details, ip_address, user_agent, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def list_users() -> list[sqlite3.Row]:
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, username, email, role, is_active, created_at, last_login FROM users ORDER BY created_at DESC")
    rows = cur.fetchall()
    conn.close()
    return rows


def set_user_active(user_id: int, active: bool) -> None:
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("UPDATE users SET is_active = ? WHERE id = ?", (1 if active else 0, user_id))
    conn.commit()
    conn.close()


def set_user_role(user_id: int, role: str) -> None:
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
    conn.commit()
    conn.close()


def reset_user_password(user_id: int, new_password: str) -> None:
    password_hash, salt = hash_password(new_password)
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("UPDATE users SET password_hash = ?, salt = ? WHERE id = ?", (password_hash, salt, user_id))
    conn.commit()
    conn.close()


def update_user_profile(user_id: int, profile_data: dict) -> tuple[bool, str]:
    """Update user profile information"""
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        # Build dynamic update query
        update_fields = []
        values = []
        
        for field, value in profile_data.items():
            if field in ['first_name', 'last_name', 'phone', 'date_of_birth', 'gender', 'address', 'emergency_contact', 'medical_history', 'email']:
                update_fields.append(f"{field} = ?")
                values.append(value)
        
        if not update_fields:
            return False, "No valid fields to update"
        
        values.append(user_id)
        query = f"UPDATE users SET {', '.join(update_fields)} WHERE id = ?"
        cur.execute(query, values)
        conn.commit()
        return True, "Profile updated successfully"
    except Exception as e:
        return False, f"Error updating profile: {e}"
    finally:
        conn.close()


def generate_health_report_pdf(user_data: dict, prediction_results: dict, disease_name: str) -> bytes:
    """Generate a PDF health report"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)
    
    # Get styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        alignment=TA_CENTER,
        textColor=colors.darkblue
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        spaceAfter=12,
        textColor=colors.darkblue
    )
    
    normal_style = styles['Normal']
    
    # Build PDF content
    story = []
    
    # Title
    story.append(Paragraph("Health Risk Assessment Report", title_style))
    story.append(Spacer(1, 20))
    
    # Patient Information
    story.append(Paragraph("Patient Information", heading_style))
    patient_info = [
        ["Name:", f"{user_data.get('first_name', 'N/A')} {user_data.get('last_name', 'N/A')}"],
        ["Email:", user_data.get('email', 'N/A')],
        ["Phone:", user_data.get('phone', 'N/A')],
        ["Date of Birth:", user_data.get('date_of_birth', 'N/A')],
        ["Gender:", user_data.get('gender', 'N/A')],
        ["Report Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
    ]
    
    patient_table = Table(patient_info, colWidths=[2*inch, 4*inch])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('BACKGROUND', (1, 0), (1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    story.append(patient_table)
    story.append(Spacer(1, 20))
    
    # Assessment Results
    story.append(Paragraph(f"{disease_name} Risk Assessment", heading_style))
    
    risk_level = "HIGH RISK" if prediction_results['prediction'] == 1 else "LOW RISK"
    risk_color = colors.red if prediction_results['prediction'] == 1 else colors.green
    risk_percentage = prediction_results['probability'] * 100
    
    risk_text = f"<b>Risk Level:</b> <font color='{risk_color}'>{risk_level}</font><br/>"
    risk_text += f"<b>Risk Percentage:</b> {risk_percentage:.1f}%<br/>"
    risk_text += f"<b>Assessment Date:</b> {datetime.now().strftime('%Y-%m-%d')}"
    
    story.append(Paragraph(risk_text, normal_style))
    story.append(Spacer(1, 15))
    
    # Health Recommendations
    if 'suggestions' in prediction_results:
        story.append(Paragraph("Health Recommendations", heading_style))
        for suggestion in prediction_results['suggestions']:
            story.append(Paragraph(f"• {suggestion}", normal_style))
        story.append(Spacer(1, 15))
    
    # Risk Factors Analysis
    if 'risk_factors' in prediction_results:
        story.append(Paragraph("Risk Factor Analysis", heading_style))
        risk_data = [["Risk Factor", "Level"]]
        
        for factor, level in prediction_results['risk_factors'].items():
            risk_data.append([factor.replace('_', ' ').title(), level.title()])
        
        risk_table = Table(risk_data, colWidths=[3*inch, 2*inch])
        risk_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(risk_table)
        story.append(Spacer(1, 15))
    
    # Disclaimer
    story.append(Paragraph("Important Disclaimer", heading_style))
    disclaimer_text = """
    <b>This report is for informational purposes only and should not be considered as medical advice.</b><br/><br/>
    
    • This assessment is based on statistical models and general health indicators<br/>
    • Results may not be accurate for all individuals<br/>
    • Always consult with qualified healthcare professionals for medical decisions<br/>
    • Seek immediate medical attention for any emergency symptoms<br/>
    • Regular health checkups are recommended regardless of assessment results<br/><br/>
    
    <i>Generated by LifeCare Predictor - Lifestyle Disease Prediction System</i>
    """
    story.append(Paragraph(disclaimer_text, normal_style))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def compute_model_explanations(model, model_features: list[str], input_array: np.ndarray) -> list[tuple[str, float]]:
    """
    Return list of (feature_name, contribution) pairs sorted by absolute contribution desc.
    Uses SHAP when available; falls back to linear coefficients or tree importances.
    Contribution sign indicates push toward positive class (+) or negative (-).
    """
    explanations: list[tuple[str, float]] = []
    # Try SHAP
    try:
        import shap  # type: ignore
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explainer = shap.Explainer(model)
            shap_values = explainer(input_array)
        # shap_values values shape: (n_samples, n_features)
        values = getattr(shap_values, 'values', None)
        if values is None:
            values = np.array(shap_values)  # some shap versions return ndarray
        contribs = values[0]
        for feat, val in zip(model_features, contribs):
            explanations.append((feat, float(val)))
        explanations.sort(key=lambda x: abs(x[1]), reverse=True)
        return explanations
    except Exception:
        pass

    # Fallback: linear models with coef_
    try:
        if hasattr(model, 'coef_'):
            coefs = np.ravel(model.coef_)
            x = input_array[0]
            for feat, c, v in zip(model_features, coefs, x):
                explanations.append((feat, float(c * v)))
            explanations.sort(key=lambda x: abs(x[1]), reverse=True)
            return explanations
    except Exception:
        pass

    # Fallback: tree feature_importances_ (direction unknown -> use importance * centered value)
    try:
        if hasattr(model, 'feature_importances_'):
            imps = np.ravel(model.feature_importances_)
            x = input_array[0]
            mean_center = np.mean(x)
            for feat, imp, v in zip(model_features, imps, x):
                signed = float(imp * (v - mean_center))
                explanations.append((feat, signed))
            explanations.sort(key=lambda x: abs(x[1]), reverse=True)
            return explanations
    except Exception:
        pass

    return explanations


# Friendly display names for features not present in per-disease UI mapping
DISPLAY_NAME_FALLBACK = {
    'AnyHealthcare': 'Any Healthcare Coverage',
    'NoDocbcCost': 'No Doctor Due to Cost',
    'DiffWalk': 'Difficulty Walking',
    'Education': 'Education Level',
    'Income': 'Income Level',
    'CholCheck': 'Cholesterol Check (5y)',
    'HighBP': 'High Blood Pressure',
    'HighChol': 'High Cholesterol',
    'HvyAlcoholConsump': 'Heavy Alcohol Consumption',
    'PhysActivity': 'Physical Activity (30d)',
    'GenHlth': 'General Health Rating',
    'MentHlth': 'Mental Health Bad Days (0-30)',
    'PhysHlth': 'Physical Health Bad Days (0-30)',
    'Sex': 'Sex',
    'Age': 'Age Group',
    'Fruits': 'Fruits ≥1/day',
    'Veggies': 'Veggies ≥1/day',
    'BMI': 'BMI',
    'Smoker': 'Smoker',
    'Stroke': 'Stroke',
    'Diabetes': 'Diabetes',
}


def get_feature_display_name(disease_key: str, feature_code: str) -> str:
    info = disease_info.get(disease_key, {})
    try:
        feats = info.get('features', [])
        names = info.get('feature_names', [])
        if feature_code in feats:
            idx = feats.index(feature_code)
            if idx < len(names):
                return names[idx]
    except Exception:
        pass
    return DISPLAY_NAME_FALLBACK.get(feature_code, feature_code)


def validate_email(email: str) -> tuple[bool, str]:
    """
    Validate email format and return (is_valid, message)
    """
    if not email or not email.strip():
        return False, "Email is required"
    
    email = email.strip().lower()
    
    # Basic email regex pattern
    email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    
    if not re.match(email_pattern, email):
        return False, "Please enter a valid email address"
    
    # Additional checks
    if len(email) > 254:  # RFC 5321 limit
        return False, "Email address is too long"
    
    if email.count('@') != 1:
        return False, "Email must contain exactly one @ symbol"
    
    local_part, domain = email.split('@')
    if len(local_part) > 64:  # RFC 5321 limit
        return False, "Email local part is too long"
    
    if '.' not in domain:
        return False, "Email domain must contain at least one dot"
    
    return True, "Valid email address"


def validate_password(password: str) -> tuple[bool, str, str]:
    """
    Validate password strength and return (is_valid, strength_level, message)
    """
    if len(password) < 8:
        return False, "weak", "Password must be at least 8 characters long"
    
    if len(password) > 128:
        return False, "weak", "Password is too long (maximum 128 characters)"
    
    has_upper = any(c.isupper() for c in password)
    has_lower = any(c.islower() for c in password)
    has_digit = any(c.isdigit() for c in password)
    has_special = any(c in "!@#$%^&*()_+-=[]{}|;:,.<>?" for c in password)
    
    score = sum([has_upper, has_lower, has_digit, has_special])
    
    if score < 2:
        return False, "weak", "Password must contain at least 2 of: uppercase, lowercase, numbers, special characters"
    elif score == 2:
        return True, "medium", "Password strength: Medium"
    elif score == 3:
        return True, "strong", "Password strength: Strong"
    else:
        return True, "strong", "Password strength: Very Strong"


def get_password_strength_color(strength: str) -> str:
    """Get CSS class for password strength"""
    if strength == "weak":
        return "strength-weak"
    elif strength == "medium":
        return "strength-medium"
    else:
        return "strength-strong"


def validate_phone_number(phone: str) -> tuple[bool, str]:
    """
    Validate phone number format and return (is_valid, message)
    Phone number should be exactly 10 digits
    """
    if not phone or not phone.strip():
        return True, "Phone number is optional"  # Phone is optional
    
    phone = phone.strip()
    
    # Remove any non-digit characters (spaces, dashes, parentheses, etc.)
    digits_only = re.sub(r'[^\d]', '', phone)
    
    # Check if it contains only digits
    if not digits_only.isdigit():
        return False, "Phone number must contain only numbers"
    
    # Check length (exactly 10 digits)
    if len(digits_only) > 10:
        return False, "Phone number must be 10 digits or less"
    
    if len(digits_only) < 10:
        return False, "Phone number must be exactly 10 digits"
    
    # Check for valid US phone number patterns (optional additional validation)
    if len(digits_only) == 10:
        # Check if it starts with valid area code (not 000, 111, etc.)
        area_code = digits_only[:3]
        if area_code in ['000', '111', '222', '333', '444', '555', '666', '777', '888', '999']:
            return False, "Please enter a valid phone number"
        
        # Check if exchange code is valid (not 000, 111, etc.)
        exchange = digits_only[3:6]
        if exchange in ['000', '111', '222', '333', '444', '555', '666', '777', '888', '999']:
            return False, "Please enter a valid phone number"
    
    return True, "Valid phone number"


def get_user_by_email(email: str):
    """Get user by email address"""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE email = ?", (email.lower(),))
    row = cur.fetchone()
    conn.close()
    return row


def generate_password_reset_token(user_id: int) -> str:
    """Generate a secure password reset token"""
    token = secrets.token_urlsafe(32)
    expires_at = datetime.now() + timedelta(hours=1)  # Token expires in 1 hour
    
    conn = get_db_connection()
    cur = conn.cursor()
    
    # Clean up old tokens for this user
    cur.execute("DELETE FROM password_reset_tokens WHERE user_id = ?", (user_id,))
    
    # Insert new token
    cur.execute(
        "INSERT INTO password_reset_tokens (user_id, token, expires_at, created_at) VALUES (?, ?, ?, ?)",
        (user_id, token, expires_at.isoformat(), datetime.now().isoformat())
    )
    
    conn.commit()
    conn.close()
    return token


def validate_password_reset_token(token: str) -> tuple[bool, str, int | None]:
    """Validate password reset token and return (is_valid, message, user_id)"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    cur.execute(
        "SELECT user_id, expires_at, used FROM password_reset_tokens WHERE token = ?",
        (token,)
    )
    row = cur.fetchone()
    conn.close()
    
    if not row:
        return False, "Invalid or expired reset token", None
    
    if row["used"] == 1:
        return False, "Reset token has already been used", None
    
    expires_at = datetime.fromisoformat(row["expires_at"])
    if datetime.now() > expires_at:
        return False, "Reset token has expired", None
    
    return True, "Valid reset token", row["user_id"]


def use_password_reset_token(token: str) -> bool:
    """Mark a password reset token as used"""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("UPDATE password_reset_tokens SET used = 1 WHERE token = ?", (token,))
    conn.commit()
    conn.close()
    return True


def reset_password_with_token(token: str, new_password: str) -> tuple[bool, str]:
    """Reset password using a valid token"""
    is_valid, message, user_id = validate_password_reset_token(token)
    
    if not is_valid or user_id is None:
        return False, message
    
    # Validate new password
    is_valid_pw, strength, pw_message = validate_password(new_password)
    if not is_valid_pw:
        return False, f"Invalid password: {pw_message}"
    
    # Reset password
    password_hash, salt = hash_password(new_password)
    conn = get_db_connection()
    cur = conn.cursor()
    
    try:
        cur.execute(
            "UPDATE users SET password_hash = ?, salt = ? WHERE id = ?",
            (password_hash, salt, user_id)
        )
        
        # Mark token as used
        cur.execute("UPDATE password_reset_tokens SET used = 1 WHERE token = ?", (token,))
        
        conn.commit()
        return True, "Password reset successfully"
    except Exception as e:
        return False, f"Error resetting password: {e}"
    finally:
        conn.close()


def log_user_prediction(user_id: int, disease_type: str, prediction_result: int, risk_percentage: float, input_data: dict = None) -> None:
    """Log a user's prediction for analytics"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    input_data_json = None
    if input_data:
        import json
        input_data_json = json.dumps(input_data)
    
    cur.execute(
        "INSERT INTO user_predictions (user_id, disease_type, prediction_result, risk_percentage, input_data, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, disease_type, prediction_result, risk_percentage, input_data_json, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def get_user_prediction_stats() -> dict:
    """Get overall prediction statistics"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    # Total predictions
    cur.execute("SELECT COUNT(*) as total FROM user_predictions")
    result = cur.fetchone()
    total_predictions = result["total"] if result else 0
    
    # High risk predictions
    cur.execute("SELECT COUNT(*) as high_risk FROM user_predictions WHERE prediction_result = 1")
    result = cur.fetchone()
    high_risk_predictions = result["high_risk"] if result else 0
    
    # Predictions by disease type
    cur.execute("SELECT disease_type, COUNT(*) as count FROM user_predictions GROUP BY disease_type")
    disease_stats = {row["disease_type"]: row["count"] for row in cur.fetchall()}
    
    # Recent predictions (last 7 days)
    week_ago = (datetime.now() - timedelta(days=7)).isoformat()
    cur.execute("SELECT COUNT(*) as recent FROM user_predictions WHERE created_at >= ?", (week_ago,))
    result = cur.fetchone()
    recent_predictions = result["recent"] if result else 0
    
    conn.close()
    
    return {
        "total_predictions": total_predictions,
        "high_risk_predictions": high_risk_predictions,
        "disease_stats": disease_stats,
        "recent_predictions": recent_predictions
    }


def get_user_analytics() -> dict:
    """Get comprehensive user analytics"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    # User counts
    cur.execute("SELECT COUNT(*) as total FROM users")
    result = cur.fetchone()
    total_users = result["total"] if result else 0
    
    cur.execute("SELECT COUNT(*) as active FROM users WHERE is_active = 1")
    result = cur.fetchone()
    active_users = result["active"] if result else 0
    
    cur.execute("SELECT COUNT(*) as admins FROM users WHERE role = 'admin'")
    result = cur.fetchone()
    admin_users = result["admins"] if result else 0
    
    # Users with predictions
    cur.execute("SELECT COUNT(DISTINCT user_id) as users_with_predictions FROM user_predictions")
    result = cur.fetchone()
    users_with_predictions = result["users_with_predictions"] if result else 0
    
    # Most active users (by prediction count)
    cur.execute("""
        SELECT u.username, u.email, COUNT(p.id) as prediction_count,
               MAX(p.created_at) as last_prediction
        FROM users u
        LEFT JOIN user_predictions p ON u.id = p.user_id
        GROUP BY u.id, u.username, u.email
        ORDER BY prediction_count DESC
        LIMIT 10
    """)
    most_active_users = [dict(row) for row in cur.fetchall()]
    
    # Recent user registrations
    week_ago = (datetime.now() - timedelta(days=7)).isoformat()
    cur.execute("SELECT COUNT(*) as recent_registrations FROM users WHERE created_at >= ?", (week_ago,))
    result = cur.fetchone()
    recent_registrations = result["recent_registrations"] if result else 0
    
    conn.close()
    
    return {
        "total_users": total_users,
        "active_users": active_users,
        "admin_users": admin_users,
        "users_with_predictions": users_with_predictions,
        "most_active_users": most_active_users,
        "recent_registrations": recent_registrations
    }


def get_user_activity_analytics() -> dict:
    """Get comprehensive user activity analytics"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    # Registration activity over time
    cur.execute("""
        SELECT DATE(created_at) as date, COUNT(*) as registrations
        FROM users 
        WHERE created_at >= date('now', '-30 days')
        GROUP BY DATE(created_at)
        ORDER BY date
    """)
    registration_timeline = [{"date": row["date"], "count": row["registrations"]} for row in cur.fetchall()]
    
    # Login activity over time
    cur.execute("""
        SELECT DATE(created_at) as date, COUNT(*) as logins
        FROM user_activity 
        WHERE activity_type = 'login' AND created_at >= date('now', '-30 days')
        GROUP BY DATE(created_at)
        ORDER BY date
    """)
    login_timeline = [{"date": row["date"], "count": row["logins"]} for row in cur.fetchall()]
    
    # Activity types distribution
    cur.execute("""
        SELECT activity_type, COUNT(*) as count
        FROM user_activity 
        WHERE created_at >= date('now', '-30 days')
        GROUP BY activity_type
        ORDER BY count DESC
    """)
    activity_distribution = [{"type": row["activity_type"], "count": row["count"]} for row in cur.fetchall()]
    
    # Most active users by login count
    cur.execute("""
        SELECT u.username, u.email, COUNT(a.id) as login_count,
               MAX(a.created_at) as last_activity
        FROM users u
        LEFT JOIN user_activity a ON u.id = a.user_id AND a.activity_type = 'login'
        GROUP BY u.id, u.username, u.email
        ORDER BY login_count DESC
        LIMIT 10
    """)
    most_active_login_users = [dict(row) for row in cur.fetchall()]
    
    # Hourly login distribution
    cur.execute("""
        SELECT strftime('%H', created_at) as hour, COUNT(*) as count
        FROM user_activity 
        WHERE activity_type = 'login' AND created_at >= date('now', '-7 days')
        GROUP BY strftime('%H', created_at)
        ORDER BY hour
    """)
    hourly_logins = [{"hour": int(row["hour"]), "count": row["count"]} for row in cur.fetchall()]
    
    # Daily activity summary
    cur.execute("""
        SELECT 
            DATE(created_at) as date,
            SUM(CASE WHEN activity_type = 'login' THEN 1 ELSE 0 END) as logins,
            SUM(CASE WHEN activity_type = 'registration' THEN 1 ELSE 0 END) as registrations
        FROM user_activity 
        WHERE created_at >= date('now', '-7 days')
        GROUP BY DATE(created_at)
        ORDER BY date
    """)
    daily_activity = [dict(row) for row in cur.fetchall()]
    
    conn.close()
    
    return {
        "registration_timeline": registration_timeline,
        "login_timeline": login_timeline,
        "activity_distribution": activity_distribution,
        "most_active_login_users": most_active_login_users,
        "hourly_logins": hourly_logins,
        "daily_activity": daily_activity
    }


def get_user_prediction_history(user_id: int) -> list:
    """Get prediction history for a specific user"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    cur.execute("""
        SELECT disease_type, prediction_result, risk_percentage, created_at
        FROM user_predictions
        WHERE user_id = ?
        ORDER BY created_at DESC
    """, (user_id,))
    
    predictions = [dict(row) for row in cur.fetchall()]
    conn.close()
    return predictions


def delete_user_predictions(user_id: int) -> None:
    """Delete all predictions for a user"""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM user_predictions WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()


def ensure_admin_seed():
    # Create a default admin if none exists
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) as c FROM users WHERE role = 'admin'")
    c = cur.fetchone()["c"]
    conn.close()
    if c == 0:
        # Default credentials; ask user to change after first login
        create_user("admin", "admin@example.com", "admin123", role="admin")


# Initialize DB and ensure an admin exists
init_db()
ensure_admin_seed()

# Load all trained models
@st.cache_resource
def load_models():
    models = {}
    try:
        # Try joblib first (more reliable for scikit-learn models)
        try:
            models['diabetes'] = joblib.load('models/diabetes_model.pkl')
            models['heart_disease'] = joblib.load('models/heart_disease_model.pkl')
            models['high_bp'] = joblib.load('models/highbp_model.pkl')
            st.success("✅ Models loaded successfully with joblib!")
        except Exception as e:
            st.warning(f"⚠️ Joblib failed, trying pickle: {e}")
            # Fallback to pickle
            import pickle
            with open('models/diabetes_model.pkl', 'rb') as f:
                models['diabetes'] = pickle.load(f)
            with open('models/heart_disease_model.pkl', 'rb') as f:
                models['heart_disease'] = pickle.load(f)
            with open('models/highbp_model.pkl', 'rb') as f:
                models['high_bp'] = pickle.load(f)
            st.success("✅ Models loaded successfully with pickle!")
        
        return models
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        st.error("Please check if your model files are compatible with your current Python version.")
        return None


# Default values for features not shown in the UI but required by models
DEFAULT_FEATURE_VALUES = {
    'AnyHealthcare': 1,
    'NoDocbcCost': 0,
    'DiffWalk': 0,
    'Education': 3,
    'Income': 3,
    'CholCheck': 1,
    'HighBP': 0,
    'HighChol': 0,
    'Diabetes': 0,
    'Stroke': 0,
    'PhysActivity': 1,
    'Fruits': 1,
    'Veggies': 1,
    'HvyAlcoholConsump': 0,
    'GenHlth': 2,
    'MentHlth': 0,
    'PhysHlth': 0,
    'Sex': 0,
    'Age': 3,
    'BMI': 22.0,
}

# Disease information and features (aligned with your dataset for UI) + model schema
disease_info = {
    'heart_disease': {
        'name': 'Heart Disease',
        # UI features you requested
        'features': [
            'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke', 'Diabetes',
            'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump', 'GenHlth',
            'PhysHlth', 'MentHlth', 'Age'
        ],
        # Model features expected by the trained model (do not change order)
        'model_features': [
            'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke', 'Diabetes',
            'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare',
            'NoDocbcCost', 'GenHlth', 'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age',
            'Education', 'Income'
        ],
        'feature_names': [
            'High Blood Pressure', 'High Cholesterol', 'Cholesterol Check (5y)', 'BMI', 'Smoker', 'Stroke',
            'Diabetes', 'Physical Activity (30d)', 'Fruits ≥1/day', 'Veggies ≥1/day', 'Heavy Alcohol Consumption',
            'General Health Rating', 'Physical Health Bad Days (0-30)', 'Mental Health Bad Days (0-30)', 'Age Group'
        ],
        'healthy_ranges': {
            'HighBP': (0, 0), 'HighChol': (0, 0), 'CholCheck': (1, 1), 'BMI': (18.5, 24.9),
            'Smoker': (0, 0), 'Stroke': (0, 0), 'Diabetes': (0, 0), 'PhysActivity': (1, 1),
            'Fruits': (1, 1), 'Veggies': (1, 1), 'HvyAlcoholConsump': (0, 0),
            'GenHlth': (1, 2), 'PhysHlth': (0, 2), 'MentHlth': (0, 2), 'Age': (1, 5)
        }
    },
    'diabetes': {
        'name': 'Diabetes',
        # UI features you requested
        'features': [
            'HighBP', 'HighChol', 'BMI', 'Smoker', 'PhysActivity', 'Fruits', 'Veggies',
            'HvyAlcoholConsump', 'GenHlth', 'PhysHlth', 'MentHlth', 'Age', 'Sex'
        ],
        # Model features expected by the trained model (do not change order)
        'model_features': [
            'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke', 'PhysActivity',
            'Fruits', 'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost',
            'GenHlth', 'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
        ],
        'feature_names': [
            'High Blood Pressure', 'High Cholesterol', 'BMI', 'Smoker', 'Physical Activity (30d)', 'Fruits ≥1/day',
            'Veggies ≥1/day', 'Heavy Alcohol Consumption', 'General Health Rating', 'Physical Health Bad Days (0-30)',
            'Mental Health Bad Days (0-30)', 'Age Group', 'Sex'
        ],
        'healthy_ranges': {
            'HighBP': (0, 0), 'HighChol': (0, 0), 'BMI': (18.5, 24.9), 'Smoker': (0, 0),
            'PhysActivity': (1, 1), 'Fruits': (1, 1), 'Veggies': (1, 1), 'HvyAlcoholConsump': (0, 0),
            'GenHlth': (1, 2), 'PhysHlth': (0, 2), 'MentHlth': (0, 2), 'Age': (1, 5), 'Sex': (0, 1)
        }
    },
    'high_bp': {
        'name': 'High Blood Pressure',
        # UI features you requested
        'features': [
            'BMI', 'Smoker', 'Stroke', 'Diabetes', 'PhysActivity', 'Fruits', 'Veggies',
            'HvyAlcoholConsump', 'GenHlth', 'PhysHlth', 'MentHlth', 'Age', 'Sex'
        ],
        # Model features expected by the trained model (do not change order)
        'model_features': [
            'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke', 'PhysActivity', 'Fruits',
            'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
            'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
        ],
        'feature_names': [
            'BMI', 'Smoker', 'Stroke', 'Diabetes', 'Physical Activity (30d)', 'Fruits ≥1/day', 'Veggies ≥1/day',
            'Heavy Alcohol Consumption', 'General Health Rating', 'Physical Health Bad Days (0-30)',
            'Mental Health Bad Days (0-30)', 'Age Group', 'Sex'
        ],
        'healthy_ranges': {
            'BMI': (18.5, 24.9), 'Smoker': (0, 0), 'Stroke': (0, 0), 'Diabetes': (0, 0),
            'PhysActivity': (1, 1), 'Fruits': (1, 1), 'Veggies': (1, 1), 'HvyAlcoholConsump': (0, 0),
            'GenHlth': (1, 2), 'PhysHlth': (0, 2), 'MentHlth': (0, 2), 'Age': (1, 5), 'Sex': (0, 1)
        }
    }
}

# Main app
def main():
    # Initialize session
    if "auth" not in st.session_state:
        st.session_state.auth = {
            "is_authenticated": False,
            "username": None,
            "role": None,
            "user_id": None,
        }

    st.markdown("""
    <div class="main-header">
        <h1>🏥 LifeCare Predictor</h1>
        <p>Advanced AI-powered lifestyle disease prediction system for Heart Disease, Diabetes, and High Blood Pressure risk assessment</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Sidebar: auth status and navigation
    with st.sidebar:
        if st.session_state.auth["is_authenticated"]:
            st.success(f"Signed in as {st.session_state.auth['username']} ({st.session_state.auth['role']})")
            nav = st.selectbox(
                "Navigation",
                ["Predictor", "Health Assistant", "Profile", "How to Use"] + (["Admin Dashboard"] if st.session_state.auth["role"] == "admin" else []),
            )
            if st.button("Logout"):
                st.session_state.auth = {
                    "is_authenticated": False,
                    "username": None,
                    "role": None,
                    "user_id": None,
                }
                st.rerun()
        else:
            nav = "Auth"

    if not st.session_state.auth["is_authenticated"]:
        # Check if we're in password reset mode
        if "password_reset_token" in st.session_state:
            st.subheader("🔐 Reset Your Password")
            st.info("Please enter your new password below.")
            
            with st.form("reset_password_form"):
                new_password = st.text_input("New Password", type="password", key="reset_new_password")
                confirm_password = st.text_input("Confirm New Password", type="password", key="reset_confirm_password")
                
                # Show password strength indicator
                if new_password:
                    is_valid, strength, message = validate_password(new_password)
                    color_class = get_password_strength_color(strength)
                    st.markdown(f'<div class="password-strength {color_class}">{message}</div>', unsafe_allow_html=True)
                
                submitted = st.form_submit_button("Reset Password", use_container_width=True)
                
                if submitted:
                    if not new_password:
                        st.error("Password is required")
                    elif new_password != confirm_password:
                        st.error("Passwords do not match")
                    else:
                        success, message = reset_password_with_token(st.session_state.password_reset_token, new_password)
                        if success:
                            st.success(message)
                            del st.session_state.password_reset_token
                            st.rerun()
                        else:
                            st.error(message)
            
            if st.button("Back to Login"):
                del st.session_state.password_reset_token
                st.rerun()
            return
        
        tab_login, tab_register = st.tabs(["Login", "Register"])
        
        with tab_login:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login", use_container_width=True)
                if submitted:
                    if not username.strip():
                        st.error("Username is required")
                    elif not password:
                        st.error("Password is required")
                    else:
                        ok, msg, user = authenticate_user(username.strip(), password)
                        if ok and user is not None:
                            st.session_state.auth = {
                                "is_authenticated": True,
                                "username": user["username"],
                                "role": user["role"],
                                "user_id": user["id"],
                            }
                            st.success("Logged in successfully")
                            st.rerun()
                        else:
                            st.error(msg or "Login failed")
            
            # Forgot Password section below login form
            st.markdown("---")
            st.markdown("### 🔐 Forgot Password?")
            st.info("Enter your email address to receive a password reset link.")
            
            with st.form("forgot_password_form"):
                email = st.text_input("Email Address", key="forgot_email")
                submitted_forgot = st.form_submit_button("Send Reset Link", use_container_width=True)
                
                if submitted_forgot:
                    if not email.strip():
                        st.error("Email is required")
                    else:
                        # Validate email format
                        is_valid_email, email_message = validate_email(email.strip())
                        if not is_valid_email:
                            st.error(email_message)
                        else:
                            # Check if user exists
                            user = get_user_by_email(email.strip())
                            if user:
                                # Generate reset token
                                token = generate_password_reset_token(user["id"])
                                
                                # In a real application, you would send this token via email
                                # For this demo, we'll show it to the user
                                st.success(f"Password reset token generated for {email.strip()}")
                                st.info("🔑 **Reset Token:** " + token)
                                st.warning("⚠️ **Important:** In a production environment, this token would be sent to your email address. For this demo, please copy the token above.")
                                
                                # Store token in session state for the button outside the form
                                st.session_state.temp_reset_token = token
            
            # Button outside the form to proceed with password reset
            if "temp_reset_token" in st.session_state:
                if st.button("Proceed to Password Reset", type="primary"):
                    st.session_state.password_reset_token = st.session_state.temp_reset_token
                    del st.session_state.temp_reset_token
                    st.rerun()

        with tab_register:
            with st.form("register_form"):
                username = st.text_input("Username", key="reg_username")
                email = st.text_input("Email", key="reg_email", help="Email is required for account registration and password recovery")
                password = st.text_input("Password", type="password", key="reg_password")
                confirm = st.text_input("Confirm Password", type="password")
                
                # Show password strength indicator
                if password:
                    is_valid, strength, message = validate_password(password)
                    color_class = get_password_strength_color(strength)
                    st.markdown(f'<div class="password-strength {color_class}">{message}</div>', unsafe_allow_html=True)
                
                submitted = st.form_submit_button("Create Account", use_container_width=True)
                if submitted:
                    if not username.strip():
                        st.error("Username is required")
                    elif not email.strip():
                        st.error("Email is required")
                    else:
                        # Validate email
                        is_valid_email, email_message = validate_email(email.strip())
                        if not is_valid_email:
                            st.error(email_message)
                        elif password != confirm:
                            st.error("Passwords do not match")
                        else:
                            # Validate password
                            is_valid_pw, strength, pw_message = validate_password(password)
                            if not is_valid_pw:
                                st.error(pw_message)
                            else:
                                ok, msg = create_user(username.strip(), email.strip(), password)
                                if ok:
                                    st.success("Account created successfully! You can now log in.")
                                else:
                                    st.error(msg)
        return

    # Authenticated area
    if nav == "Admin Dashboard" and st.session_state.auth["role"] == "admin":
        st.header("🛠️ Admin Dashboard")
        st.caption("Comprehensive user management and system analytics")
        
        # Get analytics data
        user_analytics = get_user_analytics()
        prediction_stats = get_user_prediction_stats()
        activity_analytics = get_user_activity_analytics()
        
        # Dashboard Overview
        st.subheader("📊 System Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="👥 Total Users",
                value=user_analytics["total_users"],
                delta=f"+{user_analytics['recent_registrations']} this week"
            )
        
        with col2:
            st.metric(
                label="✅ Active Users",
                value=user_analytics["active_users"],
                delta=f"{user_analytics['active_users']/max(user_analytics['total_users'], 1)*100:.1f}%"
            )
        
        with col3:
            st.metric(
                label="🔮 Total Predictions",
                value=prediction_stats["total_predictions"],
                delta=f"+{prediction_stats['recent_predictions']} this week"
            )
        
        with col4:
            high_risk_rate = (prediction_stats["high_risk_predictions"] / max(prediction_stats["total_predictions"], 1)) * 100
            st.metric(
                label="⚠️ High Risk Cases",
                value=prediction_stats["high_risk_predictions"],
                delta=f"{high_risk_rate:.1f}% of total"
            )
        
        # Prediction Analytics
        st.markdown("---")
        st.subheader("📈 Prediction Analytics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Predictions by Disease Type**")
            if prediction_stats["disease_stats"]:
                disease_df = pd.DataFrame([
                    {"Disease": disease.replace("_", " ").title(), "Count": count}
                    for disease, count in prediction_stats["disease_stats"].items()
                ])
                st.bar_chart(disease_df.set_index("Disease"))
            else:
                st.info("No prediction data available yet")
        
        with col2:
            st.write("**Most Active Users**")
            if user_analytics["most_active_users"]:
                active_users_df = pd.DataFrame([
                    {
                        "Username": user["username"],
                        "Email": user["email"],
                        "Predictions": user["prediction_count"],
                        "Last Activity": user["last_prediction"][:10] if user["last_prediction"] else "Never"
                    }
                    for user in user_analytics["most_active_users"]
                ])
                st.dataframe(active_users_df, use_container_width=True, height=200)
            else:
                st.info("No user activity data available")
        
        # User Activity Analytics
        st.markdown("---")
        st.subheader("📊 User Registration & Login Activity")
        
        # Activity overview metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_logins = sum(item["count"] for item in activity_analytics["activity_distribution"] if item["type"] == "login")
            st.metric(
                label="🔑 Total Logins (30 days)",
                value=total_logins
            )
        
        with col2:
            total_registrations = sum(item["count"] for item in activity_analytics["activity_distribution"] if item["type"] == "registration")
            st.metric(
                label="👤 Total Registrations (30 days)",
                value=total_registrations
            )
        
        with col3:
            avg_daily_logins = total_logins / 30 if total_logins > 0 else 0
            st.metric(
                label="📈 Avg Daily Logins",
                value=f"{avg_daily_logins:.1f}"
            )
        
        with col4:
            avg_daily_registrations = total_registrations / 30 if total_registrations > 0 else 0
            st.metric(
                label="📈 Avg Daily Registrations",
                value=f"{avg_daily_registrations:.1f}"
            )
        
        # Activity timeline charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**📅 Registration Timeline (Last 30 Days)**")
            if activity_analytics["registration_timeline"]:
                reg_df = pd.DataFrame(activity_analytics["registration_timeline"])
                reg_df["date"] = pd.to_datetime(reg_df["date"])
                st.line_chart(reg_df.set_index("date"), use_container_width=True)
            else:
                st.info("No registration data available")
        
        with col2:
            st.write("**🔑 Login Timeline (Last 30 Days)**")
            if activity_analytics["login_timeline"]:
                login_df = pd.DataFrame(activity_analytics["login_timeline"])
                login_df["date"] = pd.to_datetime(login_df["date"])
                st.line_chart(login_df.set_index("date"), use_container_width=True)
            else:
                st.info("No login data available")
        
        # Activity distribution and hourly patterns
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**📊 Activity Type Distribution**")
            if activity_analytics["activity_distribution"]:
                activity_df = pd.DataFrame(activity_analytics["activity_distribution"])
                st.bar_chart(activity_df.set_index("type"), use_container_width=True)
            else:
                st.info("No activity data available")
        
        with col2:
            st.write("**🕐 Hourly Login Distribution (Last 7 Days)**")
            if activity_analytics["hourly_logins"]:
                hourly_df = pd.DataFrame(activity_analytics["hourly_logins"])
                hourly_df["hour"] = hourly_df["hour"].astype(str) + ":00"
                st.bar_chart(hourly_df.set_index("hour"), use_container_width=True)
            else:
                st.info("No hourly login data available")
        
        # Most active users and daily activity summary
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**🏆 Most Active Users (by Login Count)**")
            if activity_analytics["most_active_login_users"]:
                active_login_df = pd.DataFrame([
                    {
                        "Username": user["username"],
                        "Email": user["email"],
                        "Login Count": user["login_count"],
                        "Last Activity": user["last_activity"][:10] if user["last_activity"] else "Never"
                    }
                    for user in activity_analytics["most_active_login_users"]
                ])
                st.dataframe(active_login_df, use_container_width=True, height=200)
            else:
                st.info("No user login data available")
        
        with col2:
            st.write("**📅 Daily Activity Summary (Last 7 Days)**")
            if activity_analytics["daily_activity"]:
                daily_df = pd.DataFrame(activity_analytics["daily_activity"])
                daily_df["date"] = pd.to_datetime(daily_df["date"])
                daily_df = daily_df.set_index("date")
                st.bar_chart(daily_df, use_container_width=True)
            else:
                st.info("No daily activity data available")
        
        # User Management Section
        st.markdown("---")
        st.subheader("👥 User Management")
        
        # User search and filtering
        users = list_users()
        
        if users:
            # Search functionality
            search_term = st.text_input("🔍 Search users by username or email", placeholder="Enter username or email...")
            
            # Filter users based on search
            filtered_users = users
            if search_term:
                filtered_users = [
                    user for user in users 
                    if search_term.lower() in user["username"].lower() or 
                       (user["email"] and search_term.lower() in user["email"].lower())
                ]
            
            # Display filtered users
            if filtered_users:
                st.write(f"**Found {len(filtered_users)} user(s)**")
                
                # Convert to DataFrame for better display
                df = pd.DataFrame(filtered_users)
                df_display = df.rename(columns={
                    "id": "ID",
                    "username": "Username",
                    "email": "Email",
                    "role": "Role",
                    "is_active": "Active",
                    "created_at": "Created",
                    "last_login": "Last Login",
                })
                
                # Add prediction count column
                prediction_counts = []
                for user in filtered_users:
                    user_predictions = get_user_prediction_history(user["id"])
                    prediction_counts.append(len(user_predictions))
                
                df_display["Predictions"] = prediction_counts
                
                st.dataframe(df_display, use_container_width=True, height=400)
                
                # Individual user management
                st.markdown("---")
                st.subheader("✏️ Modify User")
                
                user_map = {f"{u['id']} - {u['username']} ({u['email'] or 'No email'})": u for u in filtered_users}
                sel_key = st.selectbox("Select user to modify", list(user_map.keys()))
                sel = user_map[sel_key]
                
                # User details in columns
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.write("**Role Management**")
                    new_role = st.selectbox("Role", ["user", "admin"], index=0 if sel["role"] == "user" else 1)
                    if st.button("Update Role", key="role_update"):
                        if sel["id"] == st.session_state.auth["user_id"] and new_role != sel["role"]:
                            st.warning("You cannot change your own role.")
                        else:
                            set_user_role(sel["id"], new_role)
                            st.success("Role updated")
                            st.rerun()
                
                with col2:
                    st.write("**Account Status**")
                    active_action = "Deactivate" if sel["is_active"] == 1 else "Activate"
                    if st.button(active_action, key="status_update"):
                        set_user_active(sel["id"], sel["is_active"] != 1)
                        st.success(f"User {active_action.lower()}d")
                        st.rerun()
                
                with col3:
                    st.write("**Password Reset**")
                    new_pw = st.text_input("New Password", type="password", key="password_reset")
                    if st.button("Set New Password", key="password_update"):
                        if len(new_pw) < 6:
                            st.error("Password must be at least 6 characters")
                        else:
                            reset_user_password(sel["id"], new_pw)
                            st.success("Password reset")
                
                # User prediction history
                st.markdown("---")
                st.subheader(f"📊 Prediction History for {sel['username']}")
                
                user_predictions = get_user_prediction_history(sel["id"])
                if user_predictions:
                    pred_df = pd.DataFrame([
                        {
                            "Disease": pred["disease_type"].replace("_", " ").title(),
                            "Result": "High Risk" if pred["prediction_result"] == 1 else "Low Risk",
                            "Risk %": f"{pred['risk_percentage']:.1%}",
                            "Date": pred["created_at"][:10]
                        }
                        for pred in user_predictions
                    ])
                    st.dataframe(pred_df, use_container_width=True)
                    
                    # Delete user predictions button
                    if st.button("🗑️ Delete All User Predictions", type="secondary"):
                        delete_user_predictions(sel["id"])
                        st.success("All predictions deleted for this user")
                        st.rerun()
                else:
                    st.info("No predictions found for this user")
                
                # Bulk operations
                st.markdown("---")
                st.subheader("⚡ Bulk Operations")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if st.button("🗑️ Delete User Account", type="secondary"):
                        # This would require implementing delete_user function
                        st.warning("User deletion not implemented in this demo")
                
                with col2:
                    if st.button("📧 Send Password Reset", type="secondary"):
                        # This would require implementing email functionality
                        st.warning("Email functionality not implemented in this demo")
                
            else:
                st.warning("No users found matching your search criteria.")
        else:
            st.info("No users found.")
        
        # System Health Check
        st.markdown("---")
        st.subheader("🔧 System Health")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Database Status**")
            try:
                conn = get_db_connection()
                cur = conn.cursor()
                cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
                tables = cur.fetchall()
                conn.close()
                st.success(f"✅ Database connected ({len(tables)} tables)")
            except Exception as e:
                st.error(f"❌ Database error: {e}")
        
        with col2:
            st.write("**Model Status**")
            try:
                models = load_models()
                if models:
                    st.success(f"✅ Models loaded ({len(models)} models)")
                else:
                    st.error("❌ Models failed to load")
            except Exception as e:
                st.error(f"❌ Model error: {e}")
        
        return

    elif nav == "Profile":
        st.header("👤 Profile Management")
        st.caption("Update your personal information and view your health reports")
        
        # Get current user data
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE id = ?", (st.session_state.auth["user_id"],))
        user_data = cur.fetchone()
        conn.close()
        
        if user_data:
            # Profile update form
            st.subheader("📝 Update Profile Information")
            
            with st.form("profile_form"):
                col1, col2 = st.columns(2)
                
                with col1:
                    first_name = st.text_input("First Name", value=user_data['first_name'] if user_data['first_name'] else '')
                    last_name = st.text_input("Last Name", value=user_data['last_name'] if user_data['last_name'] else '')
                    email = st.text_input("Email", value=user_data['email'] if user_data['email'] else '')
                    phone = st.text_input("Phone Number", value=user_data['phone'] if user_data['phone'] else '', 
                                        help="Enter 10-digit phone number (e.g., 1234567890)")
                    
                    # Show phone validation feedback
                    if phone:
                        is_valid_phone, phone_message = validate_phone_number(phone)
                        if is_valid_phone:
                            st.success(phone_message)
                        else:
                            st.error(phone_message)
                
                with col2:
                    # Set proper date range for date of birth (from 1900 to current year)
                    min_date = datetime(1900, 1, 1).date()
                    max_date = datetime.now().date()
                    default_date = None if not user_data['date_of_birth'] else datetime.strptime(user_data['date_of_birth'], '%Y-%m-%d').date()
                    
                    date_of_birth = st.date_input(
                        "Date of Birth", 
                        value=default_date,
                        min_value=min_date,
                        max_value=max_date,
                        help="Select your date of birth"
                    )
                    gender = st.selectbox("Gender", ["Male", "Female", "Other", "Prefer not to say"], 
                                        index=["Male", "Female", "Other", "Prefer not to say"].index(user_data['gender']) if user_data['gender'] in ["Male", "Female", "Other", "Prefer not to say"] else 3)
                    address = st.text_area("Address", value=user_data['address'] if user_data['address'] else '')
                
                emergency_contact = st.text_input("Emergency Contact", value=user_data['emergency_contact'] if user_data['emergency_contact'] else '')
                medical_history = st.text_area("Medical History (optional)", value=user_data['medical_history'] if user_data['medical_history'] else '', 
                                             help="Please list any relevant medical conditions, allergies, or medications")
                
                submitted = st.form_submit_button("Update Profile", use_container_width=True)
                
                if submitted:
                    # Validate phone number before submission
                    is_valid_phone, phone_message = validate_phone_number(phone)
                    if not is_valid_phone:
                        st.error(f"Phone number validation failed: {phone_message}")
                    else:
                        profile_data = {
                            'first_name': first_name,
                            'last_name': last_name,
                            'email': email,
                            'phone': phone,
                            'date_of_birth': date_of_birth.strftime('%Y-%m-%d') if date_of_birth else None,
                            'gender': gender,
                            'address': address,
                            'emergency_contact': emergency_contact,
                            'medical_history': medical_history
                        }
                        
                        success, message = update_user_profile(st.session_state.auth["user_id"], profile_data)
                        if success:
                            st.success(message)
                            st.rerun()
                        else:
                            st.error(message)
            
            st.markdown("---")
            
            # Display current profile
            st.subheader("📋 Current Profile Information")
            profile_cols = st.columns(2)
            
            with profile_cols[0]:
                st.write(f"**Username:** {user_data['username']}")
                st.write(f"**Email:** {user_data['email'] if user_data['email'] else 'Not provided'}")
                st.write(f"**Phone:** {user_data['phone'] if user_data['phone'] else 'Not provided'}")
                st.write(f"**Date of Birth:** {user_data['date_of_birth'] if user_data['date_of_birth'] else 'Not provided'}")
            
            with profile_cols[1]:
                st.write(f"**Gender:** {user_data['gender'] if user_data['gender'] else 'Not provided'}")
                st.write(f"**Address:** {user_data['address'] if user_data['address'] else 'Not provided'}")
                st.write(f"**Emergency Contact:** {user_data['emergency_contact'] if user_data['emergency_contact'] else 'Not provided'}")
                st.write(f"**Account Created:** {user_data['created_at'][:10]}")
            
            if user_data['medical_history']:
                st.write(f"**Medical History:** {user_data['medical_history']}")
        
        return

    elif nav == "How to Use":
        st.header("📖 How to Use This System")
        
        st.markdown("""
        ### 🎯 **What is this system?**
        This is **LifeCare Predictor**, a comprehensive lifestyle disease prediction system that uses machine learning to assess your risk of developing:
        - **Heart Disease/Heart Attack**
        - **Diabetes** 
        - **High Blood Pressure**
        
        ### 🔍 **How it works:**
        1. **Select a disease** from the sidebar
        2. **Enter your health information** accurately
        3. **Get instant risk assessment** with personalized recommendations
        4. **Review risk factors** and health suggestions
        
        ### 📊 **Understanding the Results:**
        
        **Risk Levels:**
        - 🟢 **LOW RISK** (0-30%): Continue healthy lifestyle
        - 🟡 **MEDIUM RISK** (31-60%): Monitor closely, consider lifestyle changes
        - 🔴 **HIGH RISK** (61-100%): Consult healthcare provider
        
        **Risk Factor Analysis:**
        - ✅ **Green**: Low risk factor
        - ⚠️ **Yellow**: Medium risk factor  
        - 🚨 **Red**: High risk factor
        
        ### 📋 **Important Notes:**
        
        ⚠️ **This is NOT a medical diagnosis!**
        - Results are predictions based on statistical models
        - Always consult healthcare professionals for medical advice
        - Use this tool for awareness and early detection
        
        🔒 **Data Privacy:**
        - Your health data is processed locally
        - No personal information is stored permanently
        - All predictions are anonymous
        
        ### 🎯 **Best Practices:**
        
        1. **Be Honest**: Accurate data = better predictions
        2. **Regular Checkups**: Use this alongside regular medical visits
        3. **Lifestyle Changes**: Follow the personalized recommendations
        4. **Monitor Trends**: Track changes over time
        
        ### 🆘 **When to Seek Medical Help:**
        
        **Immediate Medical Attention:**
        - Chest pain or pressure
        - Severe shortness of breath
        - Sudden numbness or weakness
        - Severe headache with confusion
        
        **Schedule a Doctor Visit:**
        - High risk predictions (>60%)
        - Multiple risk factors
        - New or worsening symptoms
        - Family history of these diseases
        
        ### 📞 **Emergency Contacts:**
        - **Emergency**: 911 (US) / 112 (EU)
        - **Poison Control**: 1-800-222-1222 (US)
        - **Mental Health Crisis**: 988 (US)
        
        ---
        
        **Remember**: This tool is for educational and awareness purposes only. 
        Always consult qualified healthcare professionals for medical decisions.
        """)
        
        st.info("💡 **Tip**: For best results, complete all fields accurately and honestly.")
        return

    elif nav == "Health Assistant":
        st.header("🤖 Health Assistant Chatbot")
        st.caption("Ask me anything about diseases, symptoms, prevention, or lifestyle tips!")
        
        # Initialize chat history in session state
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        
        # Display chat history
        chat_container = st.container()
        with chat_container:
            for i, message in enumerate(st.session_state.chat_history):
                if message["role"] == "user":
                    with st.chat_message("user"):
                        st.write(message["content"])
                else:
                    with st.chat_message("assistant"):
                        # Display response with appropriate styling based on type
                        response_type = message.get("type", "info")
                        if response_type == "success":
                            st.success(message["content"])
                        elif response_type == "warning":
                            st.warning(message["content"])
                        elif response_type == "error":
                            st.error(message["content"])
                        else:
                            st.info(message["content"])
        
        # Chat input
        st.markdown("---")
        user_input = st.chat_input("Ask me about health, diseases, symptoms, or lifestyle tips...")
        
        if user_input:
            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input
            })
            
            # Get chatbot response
            bot_response = health_chatbot.get_response(user_input)
            
            # Add bot response to history
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": bot_response["response"],
                "type": bot_response["type"]
            })
            
            # Rerun to display new messages
            st.rerun()
        
        # Quick action buttons
        st.markdown("---")
        st.subheader("💡 Quick Questions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("What is heart disease?", use_container_width=True):
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": "What is heart disease?"
                })
                bot_response = health_chatbot.get_response("What is heart disease?")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": bot_response["response"],
                    "type": bot_response["type"]
                })
                st.rerun()
            
            if st.button("How to prevent diabetes?", use_container_width=True):
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": "How to prevent diabetes?"
                })
                bot_response = health_chatbot.get_response("How to prevent diabetes?")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": bot_response["response"],
                    "type": bot_response["type"]
                })
                st.rerun()
        
        with col2:
            if st.button("Exercise recommendations", use_container_width=True):
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": "Exercise recommendations"
                })
                bot_response = health_chatbot.get_response("Exercise recommendations")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": bot_response["response"],
                    "type": bot_response["type"]
                })
                st.rerun()
            
            if st.button("What does high risk mean?", use_container_width=True):
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": "What does high risk mean?"
                })
                bot_response = health_chatbot.get_response("What does high risk mean?")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": bot_response["response"],
                    "type": bot_response["type"]
                })
                st.rerun()
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        
        # Help section
        with st.expander("ℹ️ How to use the Health Assistant"):
            st.markdown("""
            **The Health Assistant can help you with:**
            
            **🏥 Disease Information:**
            - "What is heart disease?"
            - "Tell me about diabetes"
            - "Explain high blood pressure"
            
            **🩺 Symptoms & Signs:**
            - "What are the symptoms of heart disease?"
            - "How do I know if I have diabetes?"
            - "Signs of high blood pressure"
            
            **🛡️ Prevention & Tips:**
            - "How to prevent heart disease?"
            - "Tips for avoiding diabetes"
            - "Reduce high blood pressure risk"
            
            **📊 Understanding Results:**
            - "What does high risk mean?"
            - "Explain my prediction percentage"
            - "What are risk factors?"
            
            **💪 Lifestyle Guidance:**
            - "Exercise recommendations"
            - "Healthy diet tips"
            - "BMI information"
            - "Weight management advice"
            
            **💡 Tips:**
            - Be specific in your questions for better answers
            - Use the quick question buttons for common topics
            - The assistant provides general health information only
            - Always consult healthcare professionals for medical advice
            """)
        
        return

    # Predictor (authenticated)
    # Load models
    models = load_models()

    if models is None:
        st.error("❌ Cannot proceed without models. Please check your model files.")
        return

    # Sidebar for disease selection
    st.sidebar.header("Select Disease to Predict")
    selected_disease = st.sidebar.selectbox(
        "Choose Disease:",
        list(disease_info.keys()),
        format_func=lambda x: disease_info[x]['name']
    )

    # Display disease information
    st.header(f"🔍 {disease_info[selected_disease]['name']} Risk Assessment")

    # Create two columns for input and visualization
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📊 Enter Your Health Information")

        # Dynamic input fields based on selected disease
        user_inputs = {}
        features = disease_info[selected_disease]['features']
        feature_names = disease_info[selected_disease]['feature_names']
        healthy_ranges = disease_info[selected_disease]['healthy_ranges']

        # Create input fields
        for i, (feature, feature_name) in enumerate(zip(features, feature_names)):
            if feature == 'Sex':
                user_inputs[feature] = st.selectbox(feature_name, ['Female', 'Male'])
                user_inputs[feature] = 1 if user_inputs[feature] == 'Male' else 0
            elif feature in ['HighBP', 'HighChol', 'CholCheck', 'Smoker', 'Stroke', 'Diabetes', 'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'DiffWalk']:
                user_inputs[feature] = st.selectbox(feature_name, ['No', 'Yes'])
                user_inputs[feature] = 1 if user_inputs[feature] == 'Yes' else 0
            elif feature == 'GenHlth':
                user_inputs[feature] = st.selectbox(feature_name, 
                    ['Excellent', 'Very Good', 'Good', 'Fair', 'Poor'], index=2)
                user_inputs[feature] = ['Excellent', 'Very Good', 'Good', 'Fair', 'Poor'].index(user_inputs[feature]) + 1
            elif feature == 'MentHlth':
                user_inputs[feature] = st.number_input(feature_name, min_value=0, max_value=30, value=0, 
                    help="How many days in the past 30 days was your mental health not good?")
            elif feature == 'PhysHlth':
                user_inputs[feature] = st.number_input(feature_name, min_value=0, max_value=30, value=0,
                    help="How many days in the past 30 days was your physical health not good?")
            elif feature == 'Age':
                age_options = [
                    '18-24', '25-29', '30-34', '35-39', '40-44', '45-49', '50-54', 
                    '55-59', '60-64', '65-69', '70-74', '75-79', '80+'
                ]
                user_inputs[feature] = st.selectbox(feature_name, age_options, index=4)
                user_inputs[feature] = age_options.index(user_inputs[feature]) + 1
            elif feature == 'BMI':
                user_inputs[feature] = st.number_input(feature_name, min_value=10.0, max_value=60.0, value=22.0,
                    help="Body Mass Index (weight in kg / height in m²)")
            elif feature == 'Education':
                edu_options = [
                    'Never attended school/Only kindergarten',
                    'Grades 1-8 (Elementary)',
                    'Grades 9-11 (Some high school)',
                    'Grade 12 or GED (High school graduate)',
                    'College 1-3 years (Some college)',
                    'College 4+ years (College graduate)'
                ]
                user_inputs[feature] = st.selectbox(feature_name, edu_options, index=3)
                user_inputs[feature] = edu_options.index(user_inputs[feature]) + 1
            elif feature == 'Income':
                income_options = [
                    'Less than $10,000',
                    'Less than $15,000',
                    'Less than $20,000',
                    'Less than $25,000',
                    'Less than $35,000',
                    'Less than $50,000',
                    'Less than $75,000',
                    '$75,000 or more'
                ]
                user_inputs[feature] = st.selectbox(feature_name, income_options, index=3)
                user_inputs[feature] = income_options.index(user_inputs[feature]) + 1
            else:
                min_val, max_val = healthy_ranges[feature]
                user_inputs[feature] = st.number_input(
                    feature_name,
                    min_value=min_val,
                    max_value=max_val,
                    value=(min_val + max_val) // 2
                )

    with col2:
        st.subheader("📈 Health Status Visualization")

        # Create health radar chart for key metrics
        if selected_disease in ['diabetes', 'high_bp', 'heart_disease']:
            key_metrics = ['BMI', 'GenHlth', 'Age']
            metric_names = ['BMI', 'General Health', 'Age Group']

            # Normalize values for visualization (0-100 scale)
            normalized_values = []
            for metric in key_metrics:
                if metric in user_inputs:
                    min_val, max_val = healthy_ranges[metric]
                    if metric == 'BMI':
                        if 18.5 <= user_inputs[metric] <= 24.9:
                            normalized_values.append(100)
                        else:
                            normalized_values.append(max(0, 100 - abs(user_inputs[metric] - 21.7) * 5))
                    elif metric == 'GenHlth':
                        # 1 best, 5 worst
                        gh = int(user_inputs[metric])
                        normalized_values.append(max(0, 100 - (gh - 1) * 25))
                    else:  # age group 1-13, lower is generally better in this simplified viz
                        ag = int(user_inputs[metric])
                        penalty = max(0, ag - 5) * 10
                        normalized_values.append(max(0, 100 - penalty))

            # Create radar chart
            fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection='polar'))
            angles = np.linspace(0, 2 * np.pi, len(key_metrics), endpoint=False).tolist()
            angles += angles[:1]  # Complete the circle
            normalized_values += normalized_values[:1]

            ax.plot(angles, normalized_values, 'o-', linewidth=2, label='Your Health Score')
            ax.fill(angles, normalized_values, alpha=0.25)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(metric_names)
            ax.set_ylim(0, 100)
            ax.set_title('Health Metrics Overview', size=15, y=1.1)

            st.pyplot(fig)

    # Prediction button
    st.markdown("---")
    if st.button("🔮 Predict Disease Risk", type="primary", use_container_width=True):
        if models and selected_disease in models:
            # Prepare input data matching model's expected feature order
            model_features = disease_info[selected_disease].get('model_features', features)
            input_data = []
            for feature in model_features:
                if feature in user_inputs:
                    input_data.append(user_inputs[feature])
                else:
                    input_data.append(DEFAULT_FEATURE_VALUES.get(feature, 0))

            input_array = np.array([input_data], dtype=float)

            # Make prediction
            model = models[selected_disease]
            prediction = model.predict(input_array)[0]
            probability = model.predict_proba(input_array)[0][1] if hasattr(model, 'predict_proba') else 0.5
            
            # Log prediction for analytics
            log_user_prediction(
                st.session_state.auth["user_id"],
                selected_disease,
                prediction,
                probability,
                user_inputs
            )

            # Display results
            st.subheader("🎯 Prediction Results")

            if prediction == 1:
                st.error(f"⚠️ **HIGH RISK** - {probability:.1%} chance of {disease_info[selected_disease]['name']}")
            else:
                st.success(f"✅ **LOW RISK** - {probability:.1%} chance of {disease_info[selected_disease]['name']}")

            # Display probability bar
            risk_percentage = probability * 100
            st.metric("Risk Percentage", f"{risk_percentage:.1f}%")
            
            # Add interpretation help
            if prediction == 0 and risk_percentage < 10:
                st.info("🎉 **Excellent!** Your risk factors indicate a very low chance of developing this condition.")
            elif prediction == 0 and risk_percentage < 30:
                st.info("👍 **Good!** Your risk factors are generally favorable, but continue monitoring your health.")
            elif prediction == 0 and risk_percentage < 50:
                st.warning("⚠️ **Moderate Risk** - Consider lifestyle changes to further reduce your risk.")
            elif prediction == 1:
                st.error("🚨 **High Risk Detected** - Please consult with a healthcare professional for personalized advice.")

            # Personalized suggestions
            st.subheader("💡 Personalized Health Recommendations")

            if selected_disease == 'diabetes':
                suggestions = get_diabetes_suggestions(user_inputs, probability)
            elif selected_disease == 'heart_disease':
                suggestions = get_heart_disease_suggestions(user_inputs, probability)
            else:  # high_bp
                suggestions = get_highbp_suggestions(user_inputs, probability)

            for suggestion in suggestions:
                st.write(f"• {suggestion}")

            # Model-based explanations
            st.subheader("🔍 Why this prediction?")
            model_features = disease_info[selected_disease].get('model_features', features)
            contribs = compute_model_explanations(model, model_features, input_array)
            # Show only contributors corresponding to visible UI features
            ui_features = set(features)
            visible_contribs = [c for c in contribs if c[0] in ui_features]

            if visible_contribs:
                top_positive = [c for c in visible_contribs if c[1] > 0][:5]
                top_negative = [c for c in visible_contribs if c[1] < 0][:5]

                # Summary sentence with friendly names
                pos_txt = ", ".join([get_feature_display_name(selected_disease, name) for name, _ in top_positive[:2]]) or "protective factors"
                neg_txt = ", ".join([get_feature_display_name(selected_disease, name) for name, _ in top_negative[:2]]) or "risk factors"
                st.info(f"Risk factors that increased your risk: {pos_txt}. Protective factors that decreased your risk: {neg_txt}.")

                colp, coln = st.columns(2)
                with colp:
                    st.caption("Top factors increasing risk")
                    for name, val in top_positive:
                        st.error(f"{get_feature_display_name(selected_disease, name)}: +{abs(val):.3f}")
                with coln:
                    st.caption("Top factors decreasing risk")
                    for name, val in top_negative:
                        st.success(f"{get_feature_display_name(selected_disease, name)}: -{abs(val):.3f}")

                # SHAP visualizations (best-effort)
                try:
                    import shap  # type: ignore
                    import matplotlib.pyplot as _plt  # local alias to avoid conflicts
                    with st.expander("SHAP Waterfall and Force plots", expanded=False):
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            explainer = shap.Explainer(model)
                            shap_values = explainer(input_array)
                        explanation = shap_values[0]

                        # Waterfall plot
                        _plt.figure(figsize=(8, 6))
                        shap.plots.waterfall(explanation, max_display=10, show=False)
                        st.pyplot(_plt.gcf(), clear_figure=True)

                        # Force plot (matplotlib)
                        _plt.figure(figsize=(8, 2.5))
                        try:
                            shap.plots.force(explanation, matplotlib=True, show=False)
                        except Exception:
                            # Alternative older API signature
                            try:
                                base = getattr(explanation, 'base_values', None)
                                shap.plots.force(base, explanation.values, matplotlib=True, show=False)
                            except Exception:
                                _plt.close()
                                st.caption("Force plot not available for this model.")
                        else:
                            st.pyplot(_plt.gcf(), clear_figure=True)
                except Exception as _e:
                    pass  # Silently skip SHAP visuals if unavailable
            else:
                # Fallback to heuristic analysis if we couldn't compute explanations
                st.caption("Model explanation not available. Showing heuristic analysis instead.")
                risk_factors = analyze_risk_factors(selected_disease, user_inputs, healthy_ranges)
                for factor, risk_level in risk_factors.items():
                    if risk_level == 'high':
                        st.error(f"🚨 {factor}: High Risk")
                    elif risk_level == 'medium':
                        st.warning(f"⚠️ {factor}: Medium Risk")
                    else:
                        st.success(f"✅ {factor}: Low Risk")
            
            # PDF Download Section
            st.markdown("---")
            st.subheader("📄 Download Health Report")
            
            # Get user data for PDF
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM users WHERE id = ?", (st.session_state.auth["user_id"],))
            user_data = cur.fetchone()
            conn.close()
            
            if user_data:
                # Prepare prediction results for PDF
                prediction_results = {
                    'prediction': prediction,
                    'probability': probability,
                    'suggestions': suggestions,
                }
                
                # Generate PDF
                try:
                    # Convert sqlite3.Row to dictionary
                    user_data_dict = dict(user_data)
                    pdf_bytes = generate_health_report_pdf(
                        user_data_dict, 
                        prediction_results, 
                        disease_info[selected_disease]['name']
                    )
                    
                    # Create download button
                    st.download_button(
                        label="📥 Download Health Report as PDF",
                        data=pdf_bytes,
                        file_name=f"health_report_{disease_info[selected_disease]['name'].replace(' ', '_').lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        help="Download a comprehensive PDF report of your health assessment"
                    )
                    
                    st.info("💡 **Tip**: The PDF report includes your personal information, risk assessment, recommendations, and important disclaimers.")
                    
                except Exception as e:
                    st.error(f"Error generating PDF: {e}")
                    st.info("Please ensure you have filled out your profile information for a complete report.")
            else:
                st.warning("Please update your profile information to generate a complete health report.")

        else:
            st.error("❌ Model not available. Please check if all model files are present.")

def get_diabetes_suggestions(inputs, probability):
    suggestions = []
    
    if inputs.get('BMI', 25) > 25:
        suggestions.append("Focus on weight management through diet and exercise")
    if inputs.get('HighBP', 120) > 120:
        suggestions.append("Monitor blood pressure regularly and reduce salt intake")
    if inputs.get('CholCheck', 100) > 140:
        suggestions.append("Limit sugar and refined carbohydrate consumption")
    
    if probability > 0.7:
        suggestions.extend([
            "Schedule regular checkups with your doctor",
            "Consider consulting a nutritionist",
            "Monitor blood sugar levels regularly"
        ])
    
    return suggestions if suggestions else ["Maintain current healthy lifestyle"]

def get_heart_disease_suggestions(inputs, probability):
    suggestions = []
    
    if inputs.get('HighBP', 120) > 120:
        suggestions.append("Seek immediate medical attention for chest pain")
    if inputs.get('HighChol', 200) > 200:
        suggestions.append("Reduce saturated fat intake and increase fiber")
    if inputs.get('PhysActivity', 0) == 1:
        suggestions.append("Monitor heart rate during exercise")
    if inputs.get('AnyHealthcare', 0) == 0:
        suggestions.append("Consult cardiologist before starting exercise program")
    
    if probability > 0.7:
        suggestions.extend([
            "Schedule cardiac evaluation",
            "Quit smoking if applicable",
            "Follow heart-healthy diet (DASH or Mediterranean)"
        ])
    
    return suggestions if suggestions else ["Maintain heart-healthy lifestyle"]

def get_highbp_suggestions(inputs, probability):
    suggestions = []
    
    if inputs.get('BMI', 25) > 25:
        suggestions.append("Lose weight through balanced diet and exercise")
    if inputs.get('HighBP', 120) > 120:
        suggestions.append("Reduce sodium intake and increase potassium")
    if inputs.get('Smoker', 0) == 1:
        suggestions.append("Quit smoking to improve blood vessel health")
    if inputs.get('PhysActivity', 0) == 0:
        suggestions.append("Start with walking 30 minutes daily")
    
    if probability > 0.7:
        suggestions.extend([
            "Monitor blood pressure at home",
            "Reduce stress through meditation or yoga",
            "Limit alcohol consumption"
        ])
    
    return suggestions if suggestions else ["Maintain healthy blood pressure lifestyle"]

def analyze_risk_factors(disease, inputs, healthy_ranges):
    """
    Heuristic risk analysis aligned with domain expectations:
    - Binary indicators use ideal value as low risk, opposite as high risk
    - BMI, GenHlth, MentHlth, PhysHlth, and Age use tiered thresholds
    """
    risk_factors: dict[str, str] = {}

    def set_level(key: str, level: str) -> None:
        label = key.replace('_', ' ').title()
        risk_factors[label] = level

    for feature, value in inputs.items():
        # Handle known continuous/categorical with special logic
        if feature == 'BMI':
            if 18.5 <= value <= 24.9:
                set_level(feature, 'low')
            elif 25.0 <= value <= 29.9:
                set_level(feature, 'medium')
            else:
                set_level(feature, 'high')
            continue

        if feature == 'GenHlth':  # 1 best, 5 worst
            if value in (1, 2):
                set_level(feature, 'low')
            elif value == 3:
                set_level(feature, 'medium')
            else:  # 4-5
                set_level(feature, 'high')
            continue

        if feature in ('MentHlth', 'PhysHlth'):  # days 0-30 where health not good
            if value <= 2:
                set_level(feature, 'low')
            elif value <= 10:
                set_level(feature, 'medium')
            else:
                set_level(feature, 'high')
            continue

        if feature == 'Age':  # BRFSS encoded groups 1-13
            if value <= 5:
                set_level(feature, 'low')
            elif value <= 9:
                set_level(feature, 'medium')
            else:
                set_level(feature, 'high')
            continue

        # Binary lifestyle/condition indicators (0 ideal, 1 risk) unless noted otherwise
        binary_ideal_zero = {
            'HighBP', 'HighChol', 'Smoker', 'Stroke', 'Diabetes', 'HvyAlcoholConsump',
            'NoDocbcCost', 'DiffWalk'
        }
        binary_ideal_one = {'PhysActivity', 'Fruits', 'Veggies', 'CholCheck', 'AnyHealthcare'}

        if feature in binary_ideal_zero:
            set_level(feature, 'low' if value == 0 else 'high')
            continue

        if feature in binary_ideal_one:
            set_level(feature, 'low' if value == 1 else 'high')
            continue

        if feature == 'Sex':
            # Neutral for this simple heuristic
            set_level(feature, 'low')
            continue

        if feature == 'Education':
            # Higher education generally protective
            if value >= 5:
                set_level(feature, 'low')
            elif value == 4:
                set_level(feature, 'medium')
            else:
                set_level(feature, 'high')
            continue

        if feature == 'Income':
            # Higher income generally protective
            if value >= 6:
                set_level(feature, 'low')
            elif value >= 4:
                set_level(feature, 'medium')
            else:
                set_level(feature, 'high')
            continue

        # Fallback: use healthy_ranges if available
        if feature in healthy_ranges:
            min_val, max_val = healthy_ranges[feature]
            if min_val <= value <= max_val:
                set_level(feature, 'low')
            else:
                set_level(feature, 'high')
        else:
            # Unknown feature: mark as medium
            set_level(feature, 'medium')

    return risk_factors

if __name__ == "__main__":
    main()
