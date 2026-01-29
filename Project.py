# ==========================================
# Traffic Accident EDA – Vijayawada (2022)
# Final Year Project
# ==========================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set seaborn style
sns.set_style("whitegrid")

# Page configuration
st.set_page_config(
    page_title="Traffic Accident EDA",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better appearance with improved visibility
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        padding: 1rem;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1E3A8A, #7C3AED);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #1E3A8A;
        border-bottom: 3px solid #1E3A8A;
        padding-bottom: 0.5rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .info-box {
        background-color: #EFF6FF;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin: 1.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        color: #1E3A8A;
    }
    .info-box h4 {
        color: #1E3A8A;
        margin-top: 0;
    }
    .info-box ul {
        color: #374151;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 5px 5px 0px 0px;
        gap: 1px;
        padding: 10px 16px;
    }
</style>
""", unsafe_allow_html=True)

# Header with better design
st.markdown('<h1 class="main-header">🚦 Traffic Accident Exploratory Data Analysis</h1>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; font-size: 1.2rem; color: #4B5563; margin-bottom: 3rem;">
    <strong>Analyzing accident data to identify hotspots, time-of-day risk patterns, and common causes</strong>
</div>
""", unsafe_allow_html=True)

# ---------- LOAD DATA ----------
@st.cache_data
def load_data():
    df = pd.read_csv(
        "traffic_accidents.csv",
        sep="\t",                 # TAB separated
        encoding="utf-8-sig",     # Handle BOM
        engine="python"
    )

    # Clean column names
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_")
        .str.replace("/", "_")
    )

    # Convert Date & Time
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["Hour"] = pd.to_datetime(df["Time"], errors="coerce").dt.hour
    df["Month"] = df["Date"].dt.month
    df["Day_Name"] = df["Date"].dt.day_name()
    df["Month_Name"] = df["Date"].dt.strftime('%B')
    
    # Create time categories
    bins = [0, 6, 12, 18, 24]
    labels = ['Night (00-06)', 'Morning (06-12)', 'Afternoon (12-18)', 'Evening (18-24)']
    df['Time_Category'] = pd.cut(df['Hour'], bins=bins, labels=labels, include_lowest=True)

    return df

df = load_data()

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #1E3A8A, #7C3AED); padding: 1.5rem; border-radius: 10px; color: white; text-align: center;">
        <h2 style="margin: 0; color: white;">📊 EDA Navigation</h2>
    </div>
    """, unsafe_allow_html=True)
    
    option = st.radio(
        "Select Analysis",
        [
            "📋 Dataset Overview",
            "⏰ Time-of-Day Risk",
            "📍 Accident Hotspots",
            "🚗 Main Causes of Accidents",
            "⚠️ Severity Analysis",
            "📈 Time Patterns",
            "🛡️ Safety Measures"
        ],
        index=0,
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Add filters
    st.markdown("### 🔍 Filters")
    
    if 'Severity' in df.columns:
        severities = st.multiselect(
            "Select Severity Levels",
            options=df['Severity'].unique(),
            default=df['Severity'].unique()
        )
        df = df[df['Severity'].isin(severities)]
    
    if 'Location_City' in df.columns:
        locations = st.multiselect(
            "Select Locations",
            options=df['Location_City'].unique(),
            default=df['Location_City'].unique()[:5] if len(df['Location_City'].unique()) > 5 else df['Location_City'].unique()
        )
        df = df[df['Location_City'].isin(locations)]
    
    st.markdown("---")
    
    # Display key metrics in sidebar
    st.markdown("### 📊 Quick Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Accidents", len(df))
    with col2:
        if 'Severity' in df.columns:
            most_common_severity = df['Severity'].mode()[0] if not df['Severity'].mode().empty else 'N/A'
            st.metric("Most Common", most_common_severity)

# ---------- DATASET OVERVIEW ----------
if option == "📋 Dataset Overview":
    st.markdown('<h2 class="sub-header">📋 Dataset Overview</h2>', unsafe_allow_html=True)
    
    # Key metrics in cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card"><h3>Total Records</h3><h2>{}</h2></div>'.format(df.shape[0]), unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card"><h3>Total Columns</h3><h2>{}</h2></div>'.format(df.shape[1]), unsafe_allow_html=True)
    
    with col3:
        date_range = f"{df['Date'].min().strftime('%d %b %Y')} - {df['Date'].max().strftime('%d %b %Y')}"
        st.markdown('<div class="metric-card"><h3>Date Range</h3><h4>{}</h4></div>'.format(date_range), unsafe_allow_html=True)
    
    with col4:
        if 'Severity' in df.columns:
            severity_types = len(df['Severity'].unique())
            st.markdown('<div class="metric-card"><h3>Severity Types</h3><h2>{}</h2></div>'.format(severity_types), unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Data preview with tabs
    tab1, tab2 = st.tabs(["📊 Data Preview", "📈 Data Info"])
    
    with tab1:
        st.dataframe(df.head(10), use_container_width=True)
    
    with tab2:
        buffer = pd.DataFrame({
            'Column': df.columns,
            'Type': df.dtypes.values,
            'Unique Values': [df[col].nunique() for col in df.columns]
        })
        st.dataframe(buffer, use_container_width=True)

# ---------- TIME OF DAY RISK ----------
elif option == "⏰ Time-of-Day Risk":
    st.markdown('<h2 class="sub-header">⏰ Time-of-Day Risk Analysis</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Create a more appealing plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Hourly distribution
        hourly_counts = df['Hour'].value_counts().sort_index()
        ax1.bar(hourly_counts.index, hourly_counts.values, 
                color=plt.cm.viridis(hourly_counts.values / hourly_counts.values.max()),
                edgecolor='black')
        ax1.set_title("📊 Accidents by Hour of Day", fontsize=14, fontweight='bold')
        ax1.set_xlabel("Hour", fontsize=12)
        ax1.set_ylabel("Number of Accidents", fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # Time category distribution
        time_cat_counts = df['Time_Category'].value_counts()
        colors = ['#EF4444', '#3B82F6', '#10B981', '#F59E0B']  # Better color contrast
        ax2.pie(time_cat_counts.values, labels=time_cat_counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90, textprops={'color': 'black', 'fontsize': 10})
        ax2.set_title("🕒 Accident Distribution by Time Categories", fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("### 📈 Peak Hours Analysis")
        
        # Display top 3 peak hours
        peak_hours = hourly_counts.nlargest(3)
        for i, (hour, count) in enumerate(peak_hours.items()):
            st.markdown(f"""
            <div style="background: {'#FEF3C7' if i==0 else '#E5E7EB'}; 
                        padding: 1rem; border-radius: 10px; margin: 0.5rem 0; border: 2px solid {'#F59E0B' if i==0 else '#9CA3AF'};">
                <h4 style="margin: 0; color: #1F2937;"> #{i+1}: {hour}:00 HRS</h4>
                <p style="margin: 0; font-size: 1.2rem; color: #1F2937;"><strong>{count}</strong> accidents</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
            <h4>📌 Key Insights:</h4>
            <ul>
                <li>Peak accident hours: <strong>Morning (8-10 AM)</strong> & <strong>Evening (6-8 PM)</strong></li>
                <li>Lowest risk during <strong>early morning (2-5 AM)</strong></li>
                <li>Evening rush hour shows highest severity</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# ---------- ACCIDENT HOTSPOTS ----------
elif option == "📍 Accident Hotspots":
    st.markdown('<h2 class="sub-header">📍 Accident Hotspots (High-Risk Locations)</h2>', unsafe_allow_html=True)
    
    # Top 10 locations
    top_locations = df['Location_City'].value_counts().head(10)
    
    # Create bar chart with gradient colors
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.plasma(range(len(top_locations)))
    bars = ax.barh(top_locations.index, top_locations.values, color=colors)
    
    ax.set_title("🚨 Top 10 Accident-Prone Locations", fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel("Number of Accidents", fontsize=12)
    ax.set_ylabel("Location", fontsize=12)
    ax.invert_yaxis()  # Highest on top
    
    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, top_locations.values)):
        ax.text(value + max(top_locations.values)*0.01, bar.get_y() + bar.get_height()/2, 
                str(value), va='center', fontweight='bold', color='black')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Display hotspot details in columns
    st.markdown("### 🗺️ Hotspot Details")
    
    for i, (location, count) in enumerate(top_locations.items(), 1):
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**{i}. {location}**")
        with col2:
            st.markdown(f"<div style='background: #EF4444; color: white; padding: 0.5rem; border-radius: 5px; text-align: center;'><strong>{count}</strong> accidents</div>", unsafe_allow_html=True)
        st.progress(min(count / top_locations.max(), 1.0))
    
    st.markdown("""
    <div class="info-box">
        <h4>🚨 Immediate Actions Required:</h4>
        <ul>
            <li>Increase police presence at these locations</li>
            <li>Install speed cameras and traffic signals</li>
            <li>Improve road infrastructure and lighting</li>
            <li>Regular maintenance of road surfaces</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ---------- MAIN CAUSES ----------
elif option == "🚗 Main Causes of Accidents":
    st.markdown('<h2 class="sub-header">🚗 Main Causes of Accidents</h2>', unsafe_allow_html=True)
    
    causes = df['Cause'].value_counts()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Create donut chart with better colors
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Use a color palette with better contrast
        colors = ['#EF4444', '#3B82F6', '#10B981', '#F59E0B', '#8B5CF6', '#EC4899', '#14B8A6', '#F97316']
        
        # If there are more causes than colors, extend the palette
        if len(causes) > len(colors):
            colors = plt.cm.tab20c(range(len(causes)))
        
        wedges, texts, autotexts = ax.pie(causes.values, labels=causes.index, 
                                         autopct='%1.1f%%', startangle=90,
                                         colors=colors[:len(causes)], pctdistance=0.85,
                                         textprops={'color': 'black', 'fontsize': 10})
        
        # Draw circle for donut
        centre_circle = plt.Circle((0,0), 0.70, fc='white')
        ax.add_artist(centre_circle)
        
        ax.set_title("🔍 Distribution of Accident Causes", fontsize=16, fontweight='bold', pad=20)
        
        # Equal aspect ratio ensures pie is drawn as a circle
        ax.axis('equal')
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("### 🎯 Top Causes")
        for i, (cause, count) in enumerate(causes.head(5).items(), 1):
            st.markdown(f"""
            <div style="background: #F3F4F6; padding: 0.8rem; margin: 0.5rem 0; border-radius: 8px; border-left: 4px solid #3B82F6;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="color: #1F2937;"><strong>{i}. {cause}</strong></span>
                    <span style="background: #3B82F6; color: white; padding: 0.2rem 0.6rem; border-radius: 12px; font-weight: bold;">{count}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h4>⚠️ Prevention Strategies:</h4>
        <ul>
            <li><strong>Speeding:</strong> Implement speed cameras and stricter penalties</li>
            <li><strong>Drunk Driving:</strong> Regular breathalyzer checks, especially at night</li>
            <li><strong>Distracted Driving:</strong> Awareness campaigns about mobile phone usage</li>
            <li><strong>Weather Conditions:</strong> Improve road drainage and warning systems</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ---------- SEVERITY ANALYSIS ----------
elif option == "⚠️ Severity Analysis":
    st.markdown('<h2 class="sub-header">⚠️ Accident Severity Analysis</h2>', unsafe_allow_html=True)
    
    if 'Severity' in df.columns:
        # Severity distribution
        severity_counts = df['Severity'].value_counts()
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Create bar chart for severity distribution
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Define colors for severity levels with better contrast
            severity_colors = {
                'Fatal': '#EF4444',      # Red for fatal
                'Severe': '#F59E0B',     # Orange for severe
                'Moderate': '#3B82F6',   # Blue for moderate
                'Minor': '#10B981'       # Green for minor
            }
            
            colors = [severity_colors.get(severity, '#6B7280') for severity in severity_counts.index]
            
            bars = ax.bar(severity_counts.index, severity_counts.values, color=colors, edgecolor='black')
            
            # Add value labels on top of bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + max(severity_counts.values)*0.01,
                        f'{int(height)}', ha='center', va='bottom', fontweight='bold', color='black')
            
            ax.set_title("📊 Accident Severity Distribution", fontsize=16, fontweight='bold')
            ax.set_xlabel("Severity Level", fontsize=12)
            ax.set_ylabel("Number of Accidents", fontsize=12)
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            # Severity percentages
            st.markdown("### 📈 Severity Percentages")
            
            total = len(df)
            for severity, count in severity_counts.items():
                percentage = (count / total) * 100
                color = severity_colors.get(severity, '#6B7280')
                
                st.markdown(f"""
                <div style="background: {color}20; border: 2px solid {color}; 
                            padding: 1rem; border-radius: 10px; margin: 0.5rem 0;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="color: #1F2937; font-weight: bold;">{severity}</span>
                        <div style="text-align: right;">
                            <div style="font-size: 1.5rem; font-weight: bold; color: #1F2937;">{count}</div>
                            <div style="font-size: 0.9rem; color: #6B7280;">{percentage:.1f}% of total</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        # Severity by time of day
        if 'Time_Category' in df.columns:
            st.markdown("### 🕒 Severity by Time of Day")
            
            severity_time = pd.crosstab(df['Time_Category'], df['Severity'])
            
            fig2, ax2 = plt.subplots(figsize=(12, 6))
            severity_time.plot(kind='bar', ax=ax2, width=0.8)
            ax2.set_title("📊 Severity Distribution Across Time Categories", fontsize=14, fontweight='bold')
            ax2.set_xlabel("Time Category", fontsize=12)
            ax2.set_ylabel("Number of Accidents", fontsize=12)
            ax2.legend(title='Severity Level')
            ax2.grid(True, alpha=0.3, axis='y')
            
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig2)

# ---------- TIME PATTERNS ----------
elif option == "📈 Time Patterns":
    st.markdown('<h2 class="sub-header">📈 Temporal Patterns Analysis</h2>', unsafe_allow_html=True)
    
    if 'Month_Name' in df.columns and 'Day_Name' in df.columns:
        col1, col2 = st.columns(2)
        
        with col1:
            # Monthly trend
            monthly_counts = df['Month_Name'].value_counts()
            fig, ax = plt.subplots(figsize=(10, 6))
            monthly_counts.plot(kind='line', marker='o', color='#EF4444', linewidth=3, ax=ax)
            ax.set_title("📅 Monthly Accident Trends", fontsize=14, fontweight='bold')
            ax.set_xlabel("Month", fontsize=12)
            ax.set_ylabel("Number of Accidents", fontsize=12)
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            # Day of week trend
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            day_counts = df['Day_Name'].value_counts().reindex(day_order)
            fig, ax = plt.subplots(figsize=(10, 6))
            colors = ['#3B82F6', '#3B82F6', '#3B82F6', '#3B82F6', '#3B82F6', '#EF4444', '#EF4444']
            day_counts.plot(kind='bar', color=colors, ax=ax)
            ax.set_title("📆 Accidents by Day of Week", fontsize=14, fontweight='bold')
            ax.set_xlabel("Day", fontsize=12)
            ax.set_ylabel("Number of Accidents", fontsize=12)
            plt.xticks(rotation=45)
            st.pyplot(fig)

# ---------- SAFETY MEASURES ----------
elif option == "🛡️ Safety Measures":
    st.markdown('<h2 class="sub-header">🛡️ Safety Recommendations & Measures</h2>', unsafe_allow_html=True)
    
    # Create columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #1E3A8A, #7C3AED); color: white; padding: 2rem; border-radius: 15px;">
            <h3 style="color: white;">🚨 Immediate Actions</h3>
            <ul style="font-size: 1.1rem; color: white;">
                <li>⚡ <strong>Enforce strict speed limits</strong> using speed cameras</li>
                <li>🍺 <strong>Conduct regular drunk-driving checks</strong> at night</li>
                <li>🚓 <strong>Increase police presence</strong> at accident hotspots</li>
                <li>💡 <strong>Improve street lighting</strong> in high-risk areas</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #059669, #10B981); color: white; padding: 2rem; border-radius: 15px;">
            <h3 style="color: white;">📋 Infrastructure Improvements</h3>
            <ul style="font-size: 1.1rem; color: white;">
                <li>🛣️ <strong>Repair potholes</strong> and maintain road surfaces</li>
                <li>🚦 <strong>Optimize traffic signals</strong> at busy intersections</li>
                <li>⚠️ <strong>Install clear warning signs</strong> in accident-prone zones</li>
                <li>🅿️ <strong>Create safe pedestrian crossings</strong></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Long-term strategies
    st.markdown("### 🌟 Long-term Strategies")
    
    strategies = [
        ("🎯 Public Awareness Campaigns", "Regular campaigns on road safety, seatbelt usage, and helmet laws"),
        ("🏫 School Education Programs", "Include road safety in school curriculum"),
        ("📱 Technology Integration", "Implement smart traffic management systems"),
        ("🚔 Strict Law Enforcement", "Zero-tolerance policy for traffic violations"),
        ("🏥 Emergency Response", "Reduce ambulance response time through optimized routes"),
        ("📊 Data-Driven Decisions", "Use accident data analytics for preventive measures")
    ]
    
    for i in range(0, len(strategies), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            if i + j < len(strategies):
                title, desc = strategies[i + j]
                with col:
                    st.markdown(f"""
                    <div style="background: white; padding: 1.5rem; border-radius: 10px; 
                                border: 2px solid #3B82F6; margin: 0.5rem 0; height: 100%;">
                        <h4 style="color: #1E3A8A; margin-bottom: 0.5rem;">{title}</h4>
                        <p style="color: #4B5563; margin: 0;">{desc}</p>
                    </div>
                    """, unsafe_allow_html=True)

# ---------- FOOTER ----------
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6B7280; padding: 2rem; font-size: 0.9rem;">
    <p><strong>Traffic Accident EDA</strong> |Data Analysis Dashboard</p>
    <p>📧 Contact: project.team@lazy_bugs.edu | 📞 Helpline: 1800-XXX-XXXX</p>
</div>
""", unsafe_allow_html=True)