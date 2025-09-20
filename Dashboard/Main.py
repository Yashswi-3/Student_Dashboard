import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, date
import plotly.express as px
import plotly.graph_objects as go
from fuzzywuzzy import fuzz
from fuzzywuzzy import process
import io
import zipfile
from typing import Dict, List, Optional, Tuple, Any
import re

# Page configuration
st.set_page_config(
    page_title="Student Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'batches' not in st.session_state:
    st.session_state.batches = {}
if 'current_batch' not in st.session_state:
    st.session_state.current_batch = None
if 'current_date' not in st.session_state:
    st.session_state.current_date = date.today()

# Utility Classes and Functions
class StudentAnalytics:
    def __init__(self):
        self.data_dir = "student_data"
        self.ensure_data_dir()
    
    def ensure_data_dir(self):
        """Create data directory if it doesn't exist"""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
    
    def get_batch_path(self, batch_name: str) -> str:
        return os.path.join(self.data_dir, f"{batch_name}.json")
    
    def load_batch(self, batch_name: str) -> Dict:
        """Load batch data from file"""
        batch_path = self.get_batch_path(batch_name)
        if os.path.exists(batch_path):
            with open(batch_path, 'r') as f:
                return json.load(f)
        return self.create_empty_batch()
    
    def save_batch(self, batch_name: str, batch_data: Dict):
        """Save batch data to file"""
        batch_path = self.get_batch_path(batch_name)
        with open(batch_path, 'w') as f:
            json.dump(batch_data, f, indent=2, default=str)
    
    def create_empty_batch(self) -> Dict:
        """Create empty batch structure"""
        return {
            'roster': {},
            'sessions': {},
            'settings': {
                'weights': {'attendance': 40, 'speaking': 30, 'test': 30, 'other': 0},
                'missing_data_policy': 'renormalize',
                'attendance_smoothing': {'enabled': True, 'window': 5},
                'attendance_metric': 'duration'
            },
            'mappings': {},
            'audit_log': []
        }

analytics = StudentAnalytics()

# Scoring Functions
def calculate_weighted_score(components: Dict[str, float], weights: Dict[str, float], 
                           policy: str = 'renormalize') -> float:
    """Calculate weighted score based on policy"""
    present_components = {k: v for k, v in components.items() if v is not None}
    
    if not present_components:
        return 0.0
    
    if policy == 'renormalize':
        present_weights = {k: weights[k] for k in present_components.keys()}
        if sum(present_weights.values()) == 0:
            return 0.0
        weighted_sum = sum(components[k] * weights[k] for k in present_components.keys())
        return weighted_sum / sum(present_weights.values())
    
    elif policy == 'strict':
        total_weighted = sum((components.get(k, 0) * weights[k]) for k in weights.keys())
        total_weights = sum(weights.values())
        return total_weighted / total_weights if total_weights > 0 else 0.0
    
    elif policy == 'impute':
        # For demo purposes, using simple imputation with mean of present values
        mean_val = sum(present_components.values()) / len(present_components)
        imputed_components = {k: components.get(k, mean_val) for k in weights.keys()}
        total_weighted = sum(imputed_components[k] * weights[k] for k in weights.keys())
        total_weights = sum(weights.values())
        return total_weighted / total_weights if total_weights > 0 else 0.0
    
    return 0.0

def smooth_attendance(attendance_series: List[float], window: int = 5) -> List[float]:
    """Apply moving average smoothing to attendance"""
    if not attendance_series:
        return []
    
    smoothed = []
    for i in range(len(attendance_series)):
        start_idx = max(0, i - window + 1)
        window_values = [v for v in attendance_series[start_idx:i+1] if v is not None]
        if window_values:
            smoothed.append(sum(window_values) / len(window_values))
        else:
            smoothed.append(attendance_series[i])
    
    return smoothed

def fuzzy_match_names(target_name: str, roster_names: List[str], threshold: int = 80) -> List[Tuple[str, int]]:
    """Find fuzzy matches for a name"""
    matches = process.extract(target_name, roster_names, limit=3, scorer=fuzz.ratio)
    return [(match[0], match[1]) for match in matches if match[1] >= threshold]

# File Parsers
def parse_csv_file(uploaded_file) -> pd.DataFrame:
    """Parse CSV file"""
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error parsing CSV: {str(e)}")
        return pd.DataFrame()

def parse_attendance_csv(df: pd.DataFrame) -> Dict[str, float]:
    """Parse attendance data from CSV"""
    attendance_data = {}
    if 'name' in df.columns:
        for _, row in df.iterrows():
            name = str(row['name']).strip()
            # Look for attendance-related columns
            attendance = None
            for col in df.columns:
                if 'attendance' in col.lower() or 'duration' in col.lower():
                    attendance = row[col]
                    break
            if attendance is not None:
                try:
                    attendance_data[name] = float(attendance)
                except (ValueError, TypeError):
                    attendance_data[name] = 0.0
    return attendance_data

def parse_test_csv(df: pd.DataFrame) -> Dict[str, float]:
    """Parse test scores from CSV"""
    test_data = {}
    if 'name' in df.columns:
        for _, row in df.iterrows():
            name = str(row['name']).strip()
            score = None
            for col in df.columns:
                if 'score' in col.lower() or 'test' in col.lower() or 'marks' in col.lower():
                    score = row[col]
                    break
            if score is not None:
                try:
                    test_data[name] = float(score)
                except (ValueError, TypeError):
                    test_data[name] = 0.0
    return test_data

def simulate_vtt_parsing(uploaded_file) -> Dict[str, float]:
    """Simulate VTT file parsing for speaking time"""
    # This is a placeholder - in reality, you'd parse VTT files
    content = str(uploaded_file.read(), "utf-8")
    speaking_data = {}
    
    # Simple simulation based on content length
    lines = content.split('\n')
    for line in lines:
        if '-->' in line:  # VTT timestamp line
            continue
        if line.strip() and not line.startswith('WEBVTT'):
            # Extract speaker names (basic simulation)
            words = line.split()
            if words:
                speaker = words[0].rstrip(':')
                if speaker.isalpha():
                    speaking_data[speaker] = speaking_data.get(speaker, 0) + len(words)
    
    # Convert word counts to percentages
    if speaking_data:
        max_words = max(speaking_data.values())
        speaking_data = {k: (v / max_words) * 100 for k, v in speaking_data.items()}
    
    return speaking_data

# Sidebar Configuration
def render_sidebar():
    st.sidebar.title("📊 Student Analytics")
    
    # Batch Management
    st.sidebar.subheader("Batch Management")
    
    # Create new batch
    with st.sidebar.expander("Create New Batch"):
        new_batch_name = st.text_input("Batch Name", key="new_batch")
        if st.button("Create Batch"):
            if new_batch_name and new_batch_name not in st.session_state.batches:
                st.session_state.batches[new_batch_name] = analytics.create_empty_batch()
                analytics.save_batch(new_batch_name, st.session_state.batches[new_batch_name])
                st.session_state.current_batch = new_batch_name
                st.success(f"Created batch: {new_batch_name}")
                st.rerun()
    
    # Select existing batch
    if st.session_state.batches:
        batch_names = list(st.session_state.batches.keys())
        current_idx = batch_names.index(st.session_state.current_batch) if st.session_state.current_batch in batch_names else 0
        selected_batch = st.sidebar.selectbox("Select Batch", batch_names, index=current_idx)
        if selected_batch != st.session_state.current_batch:
            st.session_state.current_batch = selected_batch
            st.rerun()
    
    # Date picker
    st.sidebar.subheader("Session Date")
    selected_date = st.sidebar.date_input("Date", st.session_state.current_date)
    if selected_date != st.session_state.current_date:
        st.session_state.current_date = selected_date
        st.rerun()
    
    # Load existing batches
    if not st.session_state.batches:
        for file in os.listdir(analytics.data_dir):
            if file.endswith('.json'):
                batch_name = file[:-5]  # Remove .json extension
                st.session_state.batches[batch_name] = analytics.load_batch(batch_name)
                if st.session_state.current_batch is None:
                    st.session_state.current_batch = batch_name

def render_weights_config():
    """Render weights configuration in sidebar"""
    if not st.session_state.current_batch:
        return
    
    st.sidebar.subheader("Scoring Weights")
    batch_data = st.session_state.batches[st.session_state.current_batch]
    weights = batch_data['settings']['weights']
    
    # Preset buttons
    st.sidebar.write("Presets:")
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.button("Balanced", key="preset_balanced"):
            weights.update({'attendance': 40, 'speaking': 30, 'test': 30, 'other': 0})
        if st.button("Test-focused", key="preset_test"):
            weights.update({'attendance': 20, 'speaking': 20, 'test': 60, 'other': 0})
    
    with col2:
        if st.button("Attendance", key="preset_attendance"):
            weights.update({'attendance': 60, 'speaking': 20, 'test': 20, 'other': 0})
        if st.button("Speaking", key="preset_speaking"):
            weights.update({'attendance': 30, 'speaking': 50, 'test': 20, 'other': 0})
    
    # Weight sliders
    weights['attendance'] = st.sidebar.slider("Attendance", 0, 100, weights['attendance'])
    weights['speaking'] = st.sidebar.slider("Speaking", 0, 100, weights['speaking'])
    weights['test'] = st.sidebar.slider("Test", 0, 100, weights['test'])
    weights['other'] = st.sidebar.slider("Other", 0, 100, weights['other'])
    
    # Missing data policy
    st.sidebar.subheader("Missing Data Policy")
    policy_options = ['renormalize', 'strict', 'impute']
    current_policy = batch_data['settings']['missing_data_policy']
    batch_data['settings']['missing_data_policy'] = st.sidebar.selectbox(
        "Policy", policy_options, 
        index=policy_options.index(current_policy)
    )
    
    # Attendance smoothing
    st.sidebar.subheader("Attendance Smoothing")
    smoothing_settings = batch_data['settings']['attendance_smoothing']
    smoothing_settings['enabled'] = st.sidebar.checkbox("Enable Smoothing", smoothing_settings['enabled'])
    if smoothing_settings['enabled']:
        smoothing_settings['window'] = st.sidebar.slider("Window Size", 1, 10, smoothing_settings['window'])
    
    # Save changes
    analytics.save_batch(st.session_state.current_batch, batch_data)

# Main Pages
def upload_page():
    """Upload and file management page"""
    st.title("📁 File Upload")
    
    if not st.session_state.current_batch:
        st.warning("Please create or select a batch first.")
        return
    
    batch_data = st.session_state.batches[st.session_state.current_batch]
    session_key = str(st.session_state.current_date)
    
    if session_key not in batch_data['sessions']:
        batch_data['sessions'][session_key] = {'files': {}, 'data': {}}
    
    session_data = batch_data['sessions'][session_key]
    
    st.subheader(f"Upload files for {st.session_state.current_batch} - {session_key}")
    
    # Roster upload
    # FIXED VERSION - Replace the roster upload section in upload_page():

# REPLACE the entire roster upload section with this FIXED version:

    with st.expander("📋 Roster Management", expanded=len(batch_data['roster']) == 0):
        st.write("Upload roster CSV with columns: Student ID, Name, Email, Tags (or student_id, name, email, tags)")
        roster_file = st.file_uploader("Choose roster CSV", type=['csv'], key="roster_upload")
        
        if roster_file:
            df = parse_csv_file(roster_file)
            if not df.empty:
                st.write(f"Preview (showing first 5 of {len(df)} total rows):")
                st.dataframe(df.head())
                
                # Show full count and columns
                st.info(f"📊 Total rows in file: {len(df)}")
                st.info(f"📋 Columns found: {list(df.columns)}")
                
                if st.button("Save Roster"):
                    roster = {}
                    processed_count = 0
                    skipped_count = 0
                    
                    # Handle different column name formats
                    def get_column_value(row, possible_names):
                        for name in possible_names:
                            if name in row.index:
                                value = str(row.get(name, '')).strip()
                                return value if value != 'nan' else ''
                        return ''
                    
                    for _, row in df.iterrows():
                        # Handle multiple possible column names
                        student_id = get_column_value(row, ['Student ID', 'student_id', 'StudentID', 'ID'])
                        name = get_column_value(row, ['Name', 'name', 'Student Name', 'student_name'])
                        email = get_column_value(row, ['Email', 'email', 'Email Address', 'email_address'])
                        tags = get_column_value(row, ['Tags', 'tags', 'Tag', 'Batch', 'batch'])
                        
                        # Skip empty rows
                        if not student_id or not name:
                            skipped_count += 1
                            st.write(f"⚠️ Skipping row: ID='{student_id}', Name='{name}' (missing required data)")
                            continue
                            
                        roster[student_id] = {
                            'name': name,
                            'email': email,
                            'tags': tags
                        }
                        processed_count += 1
                        st.write(f"✅ Added: {name} (ID: {student_id})")
                    
                    # Save the roster
                    batch_data['roster'] = roster
                    analytics.save_batch(st.session_state.current_batch, batch_data)
                    
                    # Update session state
                    st.session_state.batches[st.session_state.current_batch] = batch_data
                    
                    if processed_count > 0:
                        st.success(f"🎉 Successfully saved {processed_count} students to roster!")
                        st.balloons()
                    else:
                        st.error("❌ No students were saved. Check your CSV format.")
                    
                    if skipped_count > 0:
                        st.warning(f"⚠️ Skipped {skipped_count} rows due to missing data")
                    
                    # Show what was actually saved
                    st.write("**Saved Students:**")
                    for sid, info in roster.items():
                        st.write(f"- {info['name']} (ID: {sid}) - {info['email']}")
                    
                    st.rerun()


    
    # Show current roster
    if batch_data['roster']:
        st.write(f"Current roster: {len(batch_data['roster'])} students")
        if st.checkbox("Show roster"):
            roster_df = pd.DataFrame.from_dict(batch_data['roster'], orient='index')
            st.dataframe(roster_df)
    
    # File uploads
    st.subheader("Session Files")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Attendance file
        st.write("**Attendance Data**")
        attendance_file = st.file_uploader("Upload attendance CSV", type=['csv'], key="attendance_upload")
        
        if attendance_file:
            df = parse_csv_file(attendance_file)
            if not df.empty:
                st.write("Preview:")
                st.dataframe(df.head(3))
                
                if st.button("Process Attendance"):
                    attendance_data = parse_attendance_csv(df)
                    session_data['files']['attendance'] = attendance_file.name
                    session_data['data']['attendance'] = attendance_data
                    analytics.save_batch(st.session_state.current_batch, batch_data)
                    st.success(f"Processed attendance for {len(attendance_data)} students")
    
    with col2:
        # Test scores file
        st.write("**Test Scores**")
        test_file = st.file_uploader("Upload test scores CSV", type=['csv'], key="test_upload")
        
        if test_file:
            df = parse_csv_file(test_file)
            if not df.empty:
                st.write("Preview:")
                st.dataframe(df.head(3))
                
                if st.button("Process Test Scores"):
                    test_data = parse_test_csv(df)
                    session_data['files']['test'] = test_file.name
                    session_data['data']['test'] = test_data
                    analytics.save_batch(st.session_state.current_batch, batch_data)
                    st.success(f"Processed test scores for {len(test_data)} students")
    
    # Speaking/VTT file
    st.write("**Speaking Data (VTT)**")
    vtt_file = st.file_uploader("Upload VTT file", type=['vtt'], key="vtt_upload")
    
    if vtt_file:
        if st.button("Process VTT"):
            speaking_data = simulate_vtt_parsing(vtt_file)
            session_data['files']['speaking'] = vtt_file.name
            session_data['data']['speaking'] = speaking_data
            analytics.save_batch(st.session_state.current_batch, batch_data)
            st.success(f"Processed speaking data for {len(speaking_data)} speakers")
    
    # Show current session files
    if session_data['files']:
        st.subheader("Current Session Files")
        for file_type, filename in session_data['files'].items():
            data_count = len(session_data['data'].get(file_type, {}))
            st.write(f"**{file_type.title()}**: {filename} ({data_count} entries)")

def session_detail_page():
    """Session detail and scoring page"""
    st.title("📊 Session Detail & Scoring")
    
    if not st.session_state.current_batch:
        st.warning("Please create or select a batch first.")
        return
    
    batch_data = st.session_state.batches[st.session_state.current_batch]
    session_key = str(st.session_state.current_date)
    
    if session_key not in batch_data['sessions']:
        st.warning("No data found for this session. Please upload files first.")
        return
    
    session_data = batch_data['sessions'][session_key]
    weights = batch_data['settings']['weights']
    policy = batch_data['settings']['missing_data_policy']
    
    st.subheader(f"Session: {session_key}")
    
    # Calculate scores for all students
    scores_data = []
    roster = batch_data['roster']
    
    for student_id, student_info in roster.items():
        name = student_info['name']
        
        # Get raw scores
        attendance = session_data['data'].get('attendance', {}).get(name)
        speaking = session_data['data'].get('speaking', {}).get(name)
        test = session_data['data'].get('test', {}).get(name)
        other = None  # Placeholder for other scores
        
        # Calculate final score
        components = {
            'attendance': attendance,
            'speaking': speaking,
            'test': test,
            'other': other
        }
        
        final_score = calculate_weighted_score(components, weights, policy)
        
        # Prepare row data
        scores_data.append({
            'student_id': student_id,
            'name': name,
            'attendance': attendance if attendance is not None else "—",
            'speaking': speaking if speaking is not None else "—",
            'test': test if test is not None else "—",
            'final_score': round(final_score, 2),
            'components_present': sum(1 for v in components.values() if v is not None)
        })
    
    # Display scores table
    scores_df = pd.DataFrame(scores_data)
    
    if not scores_df.empty:
        st.subheader("Student Scores")
        
        # Summary statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Students", len(scores_df))
        with col2:
            avg_score = scores_df['final_score'].mean()
            st.metric("Average Score", f"{avg_score:.1f}")
        with col3:
            max_score = scores_df['final_score'].max()
            st.metric("Highest Score", f"{max_score:.1f}")
        with col4:
            min_score = scores_df['final_score'].min()
            st.metric("Lowest Score", f"{min_score:.1f}")
        
        # Scores table
        st.dataframe(
            scores_df[['student_id', 'name', 'attendance', 'speaking', 'test', 'final_score']],
            use_container_width=True
        )
        
        # Score distribution chart
        fig = px.histogram(
            scores_df, 
            x='final_score', 
            nbins=10,
            title="Score Distribution",
            labels={'final_score': 'Final Score', 'count': 'Number of Students'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # File information
    st.subheader("Session Files")
    if session_data['files']:
        for file_type, filename in session_data['files'].items():
            data_count = len(session_data['data'].get(file_type, {}))
            st.write(f"**{file_type.title()}**: {filename} ({data_count} entries)")
    else:
        st.info("No files uploaded for this session.")

def formula_lab_page():
    """Formula testing and what-if analysis"""
    st.title("🧪 Formula Lab")
    
    if not st.session_state.current_batch:
        st.warning("Please create or select a batch first.")
        return
    
    batch_data = st.session_state.batches[st.session_state.current_batch]
    
    st.subheader("Test Different Scoring Formulas")
    
    # Current settings display
    current_weights = batch_data['settings']['weights']
    st.write("**Current Weights:**")
    st.write(f"Attendance: {current_weights['attendance']}, Speaking: {current_weights['speaking']}, "
             f"Test: {current_weights['test']}, Other: {current_weights['other']}")
    
    # Test weights
    st.subheader("Test New Weights")
    col1, col2 = st.columns(2)
    
    with col1:
        test_att = st.slider("Test Attendance Weight", 0, 100, current_weights['attendance'], key="test_att")
        test_speak = st.slider("Test Speaking Weight", 0, 100, current_weights['speaking'], key="test_speak")
    
    with col2:
        test_test = st.slider("Test Test Weight", 0, 100, current_weights['test'], key="test_test")
        test_other = st.slider("Test Other Weight", 0, 100, current_weights['other'], key="test_other")
    
    test_weights = {
        'attendance': test_att,
        'speaking': test_speak,
        'test': test_test,
        'other': test_other
    }
    
    # Policy selection for testing
    test_policy = st.selectbox("Test Policy", ['renormalize', 'strict', 'impute'], 
                              index=['renormalize', 'strict', 'impute'].index(batch_data['settings']['missing_data_policy']))
    
    # Calculate scores with test weights
    if st.button("Preview Changes"):
        comparison_data = []
        
        for session_key, session_data in batch_data['sessions'].items():
            for student_id, student_info in batch_data['roster'].items():
                name = student_info['name']
                
                # Get components
                components = {
                    'attendance': session_data['data'].get('attendance', {}).get(name),
                    'speaking': session_data['data'].get('speaking', {}).get(name),
                    'test': session_data['data'].get('test', {}).get(name),
                    'other': None
                }
                
                # Calculate with current and test weights
                current_score = calculate_weighted_score(components, current_weights, batch_data['settings']['missing_data_policy'])
                test_score = calculate_weighted_score(components, test_weights, test_policy)
                
                comparison_data.append({
                    'session': session_key,
                    'student_id': student_id,
                    'name': name,
                    'current_score': round(current_score, 2),
                    'test_score': round(test_score, 2),
                    'difference': round(test_score - current_score, 2)
                })
        
        if comparison_data:
            comp_df = pd.DataFrame(comparison_data)
            
            # Summary of changes
            st.subheader("Impact Preview")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                avg_change = comp_df['difference'].mean()
                st.metric("Average Change", f"{avg_change:+.2f}")
            
            with col2:
                students_improved = (comp_df['difference'] > 0).sum()
                st.metric("Students Improved", students_improved)
            
            with col3:
                students_declined = (comp_df['difference'] < 0).sum()
                st.metric("Students Declined", students_declined)
            
            # Detailed comparison
            st.subheader("Detailed Comparison")
            st.dataframe(comp_df, use_container_width=True)
            
            # Apply changes button
            if st.button("Apply These Changes", type="primary"):
                batch_data['settings']['weights'] = test_weights
                batch_data['settings']['missing_data_policy'] = test_policy
                analytics.save_batch(st.session_state.current_batch, batch_data)
                st.success("Formula changes applied!")
                st.rerun()

def student_profile_page():
    """Individual student profile and timeline"""
    st.title("👤 Student Profile")
    
    if not st.session_state.current_batch:
        st.warning("Please create or select a batch first.")
        return
    
    batch_data = st.session_state.batches[st.session_state.current_batch]
    
    if not batch_data['roster']:
        st.warning("No students in roster. Please upload roster first.")
        return
    
    # Student selection
    student_names = [info['name'] for info in batch_data['roster'].values()]
    selected_name = st.selectbox("Select Student", student_names)
    
    # Find student ID
    selected_id = None
    for sid, info in batch_data['roster'].items():
        if info['name'] == selected_name:
            selected_id = sid
            break
    
    if not selected_id:
        return
    
    student_info = batch_data['roster'][selected_id]
    
    # Display student info
    st.subheader(f"Profile: {student_info['name']}")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write(f"**Student ID:** {selected_id}")
    with col2:
        st.write(f"**Email:** {student_info.get('email', 'N/A')}")
    with col3:
        st.write(f"**Tags:** {student_info.get('tags', 'N/A')}")
    
    # Collect student data across sessions
    timeline_data = []
    weights = batch_data['settings']['weights']
    policy = batch_data['settings']['missing_data_policy']
    
    for session_key, session_data in sorted(batch_data['sessions'].items()):
        attendance = session_data['data'].get('attendance', {}).get(selected_name)
        speaking = session_data['data'].get('speaking', {}).get(selected_name)
        test = session_data['data'].get('test', {}).get(selected_name)
        
        components = {
            'attendance': attendance,
            'speaking': speaking,
            'test': test,
            'other': None
        }
        
        final_score = calculate_weighted_score(components, weights, policy)
        
        timeline_data.append({
            'session': session_key,
            'attendance': attendance,
            'speaking': speaking,
            'test': test,
            'final_score': final_score
        })
    
    if timeline_data:
        timeline_df = pd.DataFrame(timeline_data)
        
        # Performance timeline chart
        fig = go.Figure()
        
        # Add traces for each component
        for component in ['attendance', 'speaking', 'test']:
            values = [row[component] if row[component] is not None else None for _, row in timeline_df.iterrows()]
            fig.add_trace(go.Scatter(
                x=timeline_df['session'],
                y=values,
                mode='lines+markers',
                name=component.title(),
                connectgaps=False
            ))
        
        # Add final score trace
        fig.add_trace(go.Scatter(
            x=timeline_df['session'],
            y=timeline_df['final_score'],
            mode='lines+markers',
            name='Final Score',
            line=dict(width=3),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title=f"Performance Timeline - {selected_name}",
            xaxis_title="Session",
            yaxis_title="Component Scores",
            yaxis2=dict(
                title="Final Score",
                overlaying='y',
                side='right'
            ),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Session details table
        st.subheader("Session Details")
        display_df = timeline_df.copy()
        for col in ['attendance', 'speaking', 'test']:
            display_df[col] = display_df[col].fillna("—")
        display_df['final_score'] = display_df['final_score'].round(2)
        
        st.dataframe(display_df, use_container_width=True)
        
        # Summary statistics
        st.subheader("Summary Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            sessions_count = len(timeline_data)
            st.metric("Total Sessions", sessions_count)
        
        with col2:
            avg_final = timeline_df['final_score'].mean()
            st.metric("Average Score", f"{avg_final:.1f}")
        
        with col3:
            best_score = timeline_df['final_score'].max()
            st.metric("Best Score", f"{best_score:.1f}")
        
        with col4:
            attendance_avg = timeline_df['attendance'].dropna().mean() if not timeline_df['attendance'].dropna().empty else 0
            st.metric("Avg Attendance", f"{attendance_avg:.1f}%")
        
        # Export student data
        if st.button("Export Student Data"):
            csv = timeline_df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"{selected_name}_performance.csv",
                mime="text/csv"
            )
    else:
        st.info("No session data available for this student.")

def export_center_page():
    """Export and reporting center"""
    st.title("📤 Export Center")
    
    if not st.session_state.current_batch:
        st.warning("Please create or select a batch first.")
        return
    
    batch_data = st.session_state.batches[st.session_state.current_batch]
    
    st.subheader("Data Export Options")
    
    # Export current session
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Session Export**")
        session_key = str(st.session_state.current_date)
        
        if session_key in batch_data['sessions']:
            session_data = batch_data['sessions'][session_key]
            
            # Create session summary
            session_summary = []
            weights = batch_data['settings']['weights']
            policy = batch_data['settings']['missing_data_policy']
            
            for student_id, student_info in batch_data['roster'].items():
                name = student_info['name']
                
                components = {
                    'attendance': session_data['data'].get('attendance', {}).get(name),
                    'speaking': session_data['data'].get('speaking', {}).get(name),
                    'test': session_data['data'].get('test', {}).get(name),
                    'other': None
                }
                
                final_score = calculate_weighted_score(components, weights, policy)
                
                session_summary.append({
                    'student_id': student_id,
                    'name': name,
                    'email': student_info.get('email', ''),
                    'attendance': components['attendance'],
                    'speaking': components['speaking'],
                    'test': components['test'],
                    'final_score': round(final_score, 2),
                    'session_date': session_key
                })
            
            if session_summary:
                session_df = pd.DataFrame(session_summary)
                csv_data = session_df.to_csv(index=False)
                
                st.download_button(
                    label=f"Download Session {session_key}",
                    data=csv_data,
                    file_name=f"session_{session_key}_{st.session_state.current_batch}.csv",
                    mime="text/csv"
                )
        else:
            st.info("No data for current session")
    
    with col2:
        st.write("**Batch Export**")
        
        if batch_data['sessions']:
            # Create comprehensive batch data
            all_sessions_data = []
            weights = batch_data['settings']['weights']
            policy = batch_data['settings']['missing_data_policy']
            
            for session_key, session_data in batch_data['sessions'].items():
                for student_id, student_info in batch_data['roster'].items():
                    name = student_info['name']
                    
                    components = {
                        'attendance': session_data['data'].get('attendance', {}).get(name),
                        'speaking': session_data['data'].get('speaking', {}).get(name),
                        'test': session_data['data'].get('test', {}).get(name),
                        'other': None
                    }
                    
                    final_score = calculate_weighted_score(components, weights, policy)
                    
                    all_sessions_data.append({
                        'session_date': session_key,
                        'student_id': student_id,
                        'name': name,
                        'email': student_info.get('email', ''),
                        'tags': student_info.get('tags', ''),
                        'attendance': components['attendance'],
                        'speaking': components['speaking'],
                        'test': components['test'],
                        'final_score': round(final_score, 2)
                    })
            
            if all_sessions_data:
                all_sessions_df = pd.DataFrame(all_sessions_data)
                csv_data = all_sessions_df.to_csv(index=False)
                
                st.download_button(
                    label="Download Complete Batch Data",
                    data=csv_data,
                    file_name=f"batch_{st.session_state.current_batch}_complete.csv",
                    mime="text/csv"
                )
        else:
            st.info("No session data available")
    
    # Aggregated reports
    st.subheader("Aggregated Reports")
    
    if batch_data['sessions'] and batch_data['roster']:
        # Student summaries
        student_summaries = []
        weights = batch_data['settings']['weights']
        policy = batch_data['settings']['missing_data_policy']
        
        for student_id, student_info in batch_data['roster'].items():
            name = student_info['name']
            session_scores = []
            attendance_scores = []
            speaking_scores = []
            test_scores = []
            
            for session_key, session_data in batch_data['sessions'].items():
                components = {
                    'attendance': session_data['data'].get('attendance', {}).get(name),
                    'speaking': session_data['data'].get('speaking', {}).get(name),
                    'test': session_data['data'].get('test', {}).get(name),
                    'other': None
                }
                
                final_score = calculate_weighted_score(components, weights, policy)
                session_scores.append(final_score)
                
                if components['attendance'] is not None:
                    attendance_scores.append(components['attendance'])
                if components['speaking'] is not None:
                    speaking_scores.append(components['speaking'])
                if components['test'] is not None:
                    test_scores.append(components['test'])
            
            # Calculate aggregated metrics
            avg_score = np.mean(session_scores) if session_scores else 0
            max_score = max(session_scores) if session_scores else 0
            min_score = min(session_scores) if session_scores else 0
            avg_attendance = np.mean(attendance_scores) if attendance_scores else None
            avg_speaking = np.mean(speaking_scores) if speaking_scores else None
            avg_test = np.mean(test_scores) if test_scores else None
            
            student_summaries.append({
                'student_id': student_id,
                'name': name,
                'email': student_info.get('email', ''),
                'tags': student_info.get('tags', ''),
                'sessions_attended': len(session_scores),
                'average_score': round(avg_score, 2),
                'best_score': round(max_score, 2),
                'worst_score': round(min_score, 2),
                'avg_attendance': round(avg_attendance, 2) if avg_attendance is not None else None,
                'avg_speaking': round(avg_speaking, 2) if avg_speaking is not None else None,
                'avg_test': round(avg_test, 2) if avg_test is not None else None
            })
        
        summary_df = pd.DataFrame(student_summaries)
        
        # Display summary stats
        if not summary_df.empty:
            st.write("**Student Summary Statistics**")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                total_students = len(summary_df)
                st.metric("Total Students", total_students)
            with col2:
                avg_batch_score = summary_df['average_score'].mean()
                st.metric("Batch Average", f"{avg_batch_score:.1f}")
            with col3:
                top_performer = summary_df.loc[summary_df['average_score'].idxmax(), 'name']
                st.metric("Top Performer", top_performer)
            with col4:
                total_sessions = len(batch_data['sessions'])
                st.metric("Total Sessions", total_sessions)
            
            # Summary table
            st.dataframe(summary_df, use_container_width=True)
            
            # Download summary
            summary_csv = summary_df.to_csv(index=False)
            st.download_button(
                label="Download Student Summary",
                data=summary_csv,
                file_name=f"student_summary_{st.session_state.current_batch}.csv",
                mime="text/csv"
            )

def admin_page():
    """Admin and batch settings page"""
    st.title("⚙️ Admin & Batch Settings")
    
    if not st.session_state.current_batch:
        st.warning("Please create or select a batch first.")
        return
    
    batch_data = st.session_state.batches[st.session_state.current_batch]
    
    # Batch information
    st.subheader("Batch Information")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"**Batch Name:** {st.session_state.current_batch}")
        st.write(f"**Students:** {len(batch_data['roster'])}")
        st.write(f"**Sessions:** {len(batch_data['sessions'])}")
    
    with col2:
        current_settings = batch_data['settings']
        st.write("**Current Settings:**")
        st.write(f"- Missing Data Policy: {current_settings['missing_data_policy']}")
        st.write(f"- Smoothing Enabled: {current_settings['attendance_smoothing']['enabled']}")
        st.write(f"- Smoothing Window: {current_settings['attendance_smoothing']['window']}")
    
    # Roster management
    st.subheader("Roster Management")
    
    if batch_data['roster']:
        roster_df = pd.DataFrame.from_dict(batch_data['roster'], orient='index')
        roster_df.index.name = 'student_id'
        roster_df = roster_df.reset_index()
        
        # Editable roster
        with st.expander("Edit Roster", expanded=False):
            edited_roster = st.data_editor(
                roster_df,
                use_container_width=True,
                num_rows="dynamic",
                key="roster_editor"
            )
            
            if st.button("Save Roster Changes"):
                # Convert back to roster format
                new_roster = {}
                for _, row in edited_roster.iterrows():
                    if pd.notna(row['student_id']) and pd.notna(row['name']):
                        new_roster[str(row['student_id'])] = {
                            'name': str(row['name']),
                            'email': str(row.get('email', '')),
                            'tags': str(row.get('tags', ''))
                        }
                
                batch_data['roster'] = new_roster
                analytics.save_batch(st.session_state.current_batch, batch_data)
                st.success("Roster updated successfully!")
                st.rerun()
    
    # Data cleanup and maintenance
    st.subheader("Data Maintenance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Clear All Session Data", type="secondary"):
            batch_data['sessions'] = {}
            analytics.save_batch(st.session_state.current_batch, batch_data)
            st.success("All session data cleared!")
            st.rerun()
    
    with col2:
        if st.button("Reset Batch Settings", type="secondary"):
            batch_data['settings'] = analytics.create_empty_batch()['settings']
            analytics.save_batch(st.session_state.current_batch, batch_data)
            st.success("Settings reset to defaults!")
            st.rerun()
    
    # Batch backup and restore
    st.subheader("Backup & Restore")
    
    # Export batch JSON
    batch_json = json.dumps(batch_data, indent=2, default=str)
    st.download_button(
        label="Download Batch Backup (JSON)",
        data=batch_json,
        file_name=f"backup_{st.session_state.current_batch}.json",
        mime="application/json"
    )
    
    # Import batch JSON
    with st.expander("Restore from Backup"):
        uploaded_backup = st.file_uploader("Upload Batch Backup", type=['json'])
        if uploaded_backup:
            try:
                backup_data = json.load(uploaded_backup)
                st.write("Backup preview:")
                st.json({
                    "students": len(backup_data.get('roster', {})),
                    "sessions": len(backup_data.get('sessions', {})),
                    "settings": backup_data.get('settings', {})
                })
                
                if st.button("Restore Batch"):
                    st.session_state.batches[st.session_state.current_batch] = backup_data
                    analytics.save_batch(st.session_state.current_batch, backup_data)
                    st.success("Batch restored successfully!")
                    st.rerun()
            except Exception as e:
                st.error(f"Invalid backup file: {str(e)}")
    
    # Audit log
    st.subheader("Audit Log")
    if batch_data.get('audit_log'):
        audit_df = pd.DataFrame(batch_data['audit_log'])
        st.dataframe(audit_df, use_container_width=True)
    else:
        st.info("No audit log entries")

# Main application
def main():
    """Main application function"""
    # Initialize sidebar
    render_sidebar()
    
    if st.session_state.current_batch:
        render_weights_config()
    
    # Main content area
    st.markdown("---")
    
    # Navigation
    if st.session_state.current_batch:
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📁 Upload", "📊 Session Detail", "🧪 Formula Lab", 
            "👤 Student Profile", "📤 Export Center", "⚙️ Admin"
        ])
        
        with tab1:
            upload_page()
        
        with tab2:
            session_detail_page()
        
        with tab3:
            formula_lab_page()
        
        with tab4:
            student_profile_page()
        
        with tab5:
            export_center_page()
        
        with tab6:
            admin_page()
    else:
        st.info("👋 Welcome! Please create or select a batch to get started.")
        st.markdown("""
        ### Getting Started
        
        1. **Create a new batch** using the sidebar
        2. **Upload a roster CSV** with student information
        3. **Upload session files** (attendance, test scores, VTT files)
        4. **Configure scoring weights** and policies
        5. **Analyze and export** your data
        
        ### Features
        - **Flexible scoring** with multiple missing-data policies
        - **Attendance smoothing** to reduce impact of single absences  
        - **Formula testing** lab for safe experimentation
        - **Individual student** profiles and timelines
        - **Comprehensive exports** for further analysis
        - **Audit trails** and backup/restore capabilities
        """)

if __name__ == "__main__":
    main()
