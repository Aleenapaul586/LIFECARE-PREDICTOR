# LifeCare Predictor

A comprehensive lifestyle disease prediction system - an advanced web application for predicting lifestyle diseases using machine learning models.

## Features

### 🔐 User Authentication
- Secure user registration and login
- Role-based access control (User/Admin)
- Password hashing with salt

### 🏥 Disease Prediction
- **Heart Disease Risk Assessment**
- **Diabetes Risk Assessment** 
- **High Blood Pressure Risk Assessment**
- Real-time risk analysis with personalized recommendations

### 👤 Profile Management
- Complete user profile management
- Personal information updates
- Medical history tracking
- Emergency contact information

### 📄 PDF Health Reports
- Download comprehensive health reports as PDF
- Professional formatting with patient information
- Risk assessment results and recommendations
- Medical disclaimers and safety information

### 🛠️ Admin Dashboard
- User management and role assignment
- Account activation/deactivation
- Password reset functionality

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup
1. Clone or download the project files
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   Or on Windows, run:
   ```bash
   install_dependencies.bat
   ```

3. Run the application:
   ```bash
   streamlit run app.py
   ```

4. Open your browser and navigate to `http://localhost:8501`

## Usage

### First Time Setup
1. Register a new account or use the default admin credentials:
   - Username: `admin`
   - Password: `admin123`
   - **Important**: Change the default password after first login

### Getting Started
1. **Login** to your account
2. **Update your profile** with personal information
3. **Navigate to Predictor** to assess disease risks
4. **Enter health information** accurately for best results
5. **Download PDF reports** for your records

### Profile Management
- Navigate to **Profile** section
- Update personal information, medical history, and emergency contacts
- View current profile information

### PDF Reports
- After completing a health assessment, download your report as PDF
- Reports include:
  - Patient information
  - Risk assessment results
  - Personalized recommendations
  - Risk factor analysis
  - Important medical disclaimers

## Important Notes

⚠️ **Medical Disclaimer**: This system is for educational and awareness purposes only. It is NOT a substitute for professional medical advice, diagnosis, or treatment. Always consult qualified healthcare professionals for medical decisions.

🔒 **Data Privacy**: All user data is stored locally in SQLite database. No personal information is transmitted to external servers.

## Technical Details

### Dependencies
- `streamlit`: Web application framework
- `scikit-learn`: Machine learning models
- `reportlab`: PDF generation
- `pandas`, `numpy`: Data processing
- `matplotlib`, `seaborn`: Data visualization

### Database
- SQLite database (`auth.db`) for user management
- Automatic schema updates for new features

### Models
The system uses pre-trained machine learning models:
- `diabetes_model.pkl`
- `heart_disease_model.pkl` 
- `highbp_model.pkl`

## Support

For technical support or questions about the system, please refer to the "How to Use" section within the application.

## License

This project is for educational purposes. Please ensure compliance with local regulations regarding medical software and data privacy.
