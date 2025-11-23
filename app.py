import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="B2B Growth AI", layout="wide", page_icon="📈")

# Custom CSS for a professional look
st.markdown("""
    <style>
    .metric-card {background-color: #f8f9fa; border: 1px solid #e9ecef; padding: 15px; border-radius: 8px; margin-bottom: 10px;}
    .big-font {font-size: 18px !important; font-weight: bold; color: #5a5c69;}
    </style>
""", unsafe_allow_html=True)

# --- 2. SMART DATA LOADER ---
@st.cache_data
def load_data():
    def load_file(filenames):
        for name in filenames:
            try:
                return pd.read_csv(name)
            except FileNotFoundError:
                continue
        return None

    # Try simple names first, then original long names
    leads = load_file(['leads.csv', 'B2B_Complete_Dataset.xlsx - Leads Data.csv'])
    customers = load_file(['customers.csv', 'B2B_Complete_Dataset.xlsx - Customers Data.csv'])
    campaigns = load_file(['campaigns.csv', 'B2B_Complete_Dataset.xlsx - Campaigns Data.csv'])

    # Date processing if files exist
    if leads is not None:
        leads['lead_creation_date'] = pd.to_datetime(leads['lead_creation_date'])
    if customers is not None:
        customers['customer_acquisition_date'] = pd.to_datetime(customers['customer_acquisition_date'])
    if campaigns is not None:
        campaigns['start_date'] = pd.to_datetime(campaigns['start_date'])

    return leads, customers, campaigns

# --- 3. AI MODELS ---
class GrowthAI:
    def __init__(self, leads, customers):
        self.leads = leads
        self.customers = customers
        self.models = {}
        self.encoders = {}

    def train(self):
        # A. Lead Scoring (Classification)
        l_df = self.leads.copy()
        l_features = ['industry', 'company_size', 'lead_source', 'website_visits', 'product_demo_requests']
        
        for col in ['industry', 'company_size', 'lead_source']:
            le = LabelEncoder()
            l_df[col] = le.fit_transform(l_df[col].astype(str))
            self.encoders[f'lead_{col}'] = le
            
        X_lead = l_df[l_features].fillna(0)
        y_lead = l_df['converted']
        
        self.models['lead_clf'] = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_lead, y_lead)
        self.features_lead = l_features

        # B. Churn Prediction (Classification)
        c_df = self.customers.copy()
        c_features = ['support_tickets_opened', 'support_satisfaction_score', 'login_frequency_per_month']
        
        # Simple encoding
        X_churn = c_df[c_features].fillna(0)
        y_churn = c_df['churned']
        
        self.models['churn_clf'] = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_churn, y_churn)
        self.features_churn = c_features

    def get_lead_scores(self, df):
        temp = df.copy()
        for col in ['industry', 'company_size', 'lead_source']:
            le = self.encoders[f'lead_{col}']
            # Handle unseen labels safely
            temp[col] = temp[col].map(lambda s: s if s in le.classes_ else le.classes_[0])
            temp[col] = le.transform(temp[col].astype(str))
        return self.models['lead_clf'].predict_proba(temp[self.features_lead])[:, 1] * 100

    def get_churn_risk(self, df):
        return self.models['churn_clf'].predict_proba(df[self.features_churn])[:, 1] * 100

# --- 4. DASHBOARD LAYOUT ---
def main():
    st.title("🚀 AI-Driven B2B Strategy Dashboard")
    
    # Load Data
    leads, customers, campaigns = load_data()
    
    # Check if files loaded
    if leads is None or customers is None:
        st.error("⚠️ Files missing! Please ensure 'leads.csv' and 'customers.csv' are in the folder.")
        st.stop()
        
    # Initialize & Train AI
    ai = GrowthAI(leads, customers)
    ai.train()
    
    # Run Predictions
    leads['AI_Score'] = ai.get_lead_scores(leads)
    customers['Churn_Risk'] = ai.get_churn_risk(customers)

    # --- TABS ---
    tabs = st.tabs(["📢 Marketing ROI", "🎯 Lead Intelligence", "💰 Customer Retention", "🧪 Simulation Lab"])

    # === TAB 1: MARKETING ROI (Uses your NEW campaigns.csv) ===
    with tabs[0]:
        if campaigns is not None:
            st.subheader("Marketing Campaign Performance")
            
            # KPIs
            total_spend = campaigns['campaign_budget_usd'].sum()
            total_rev = campaigns['revenue_generated'].sum()
            roi = ((total_rev - total_spend) / total_spend) * 100
            
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Ad Spend", f"${total_spend:,.0f}")
            c2.metric("Revenue Generated", f"${total_rev:,.0f}")
            c3.metric("Overall ROI", f"{roi:.1f}%", delta=f"{roi:.1f}%")
            c4.metric("Avg Cost Per Lead", f"${campaigns['cost_per_lead'].mean():.2f}")
            
            # Visuals
            col1, col2 = st.columns([2, 1])
            with col1:
                fig_bubble = px.scatter(
                    campaigns, x="campaign_budget_usd", y="revenue_generated",
                    size="roi_pct", color="channel", hover_name="campaign_name",
                    title="Budget vs. Revenue (Bubble Size = ROI)",
                    labels={"campaign_budget_usd": "Budget ($)", "revenue_generated": "Revenue ($)"}
                )
                st.plotly_chart(fig_bubble, use_container_width=True)
            with col2:
                fig_bar = px.bar(
                    campaigns.groupby("channel")['roi_pct'].mean().reset_index(),
                    x='channel', y='roi_pct', color='roi_pct', title="Best ROI by Channel"
                )
                st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning("⚠️ 'campaigns.csv' not detected. Upload it to see Marketing ROI analytics.")

    # === TAB 2: LEAD INTELLIGENCE ===
    with tabs[1]:
        st.subheader("Lead Scoring & Velocity")
        
        # Pipeline Value
        weighted_pipeline = (leads['contract_value_usd'] * (leads['AI_Score']/100)).sum()
        
        k1, k2 = st.columns(2)
        k1.metric("Predicted Pipeline Value", f"${weighted_pipeline:,.0f}")
        k2.metric("Hot Leads (>75%)", len(leads[leads['AI_Score'] > 75]))
        
        # Golden Quadrant
        fig_quad = px.scatter(
            leads, x="AI_Score", y="contract_value_usd", color="industry",
            size="annual_revenue_usd", hover_data=["company_name"],
            title="Lead Prioritization Matrix (The Golden Quadrant)",
            labels={"AI_Score": "Conversion Probability (%)", "contract_value_usd": "Deal Size ($)"}
        )
        # Highlight top right area
        fig_quad.add_shape(type="rect",
            x0=75, y0=leads['contract_value_usd'].median(), x1=100, y1=leads['contract_value_usd'].max(),
            line=dict(color="Green"), fillcolor="Green", opacity=0.1
        )
        st.plotly_chart(fig_quad, use_container_width=True)

    # === TAB 3: CUSTOMER RETENTION ===
    with tabs[2]:
        st.subheader("Customer Health Monitor")
        
        # Matrix
        customers['Health'] = pd.cut(customers['support_satisfaction_score'], bins=[0, 3, 5], labels=["At Risk", "Healthy"])
        customers['Value'] = pd.qcut(customers['annual_revenue_usd'], 2, labels=["Low", "High"])
        
        c1, c2 = st.columns(2)
        with c1:
            matrix = customers.groupby(['Value', 'Health']).size().unstack()
            fig_heat = px.imshow(matrix, text_auto=True, color_continuous_scale='Reds', title="Customer Risk Heatmap")
            st.plotly_chart(fig_heat, use_container_width=True)
            
        with c2:
            st.error("⚠️ Top Churn Risks (High Value Customers)")
            risky = customers[(customers['Value'] == 'High') & (customers['Churn_Risk'] > 50)]
            st.dataframe(risky[['company_name', 'Churn_Risk', 'support_satisfaction_score']].sort_values('Churn_Risk', ascending=False))

    # === TAB 4: SIMULATION LAB ===
    with tabs[3]:
        st.header("🧪 What-If Analysis")
        st.markdown("Simulate business changes and see the AI predict the outcome.")
        
        improvement = st.slider("Scenario: Increase Customer Support Score by...", 0.0, 2.0, 0.5)
        
        # Live Simulation
        sim_data = customers.copy()
        sim_data['support_satisfaction_score'] = sim_data['support_satisfaction_score'] + improvement
        sim_data.loc[sim_data['support_satisfaction_score'] > 5, 'support_satisfaction_score'] = 5
        
        new_risk = ai.get_churn_risk(sim_data)
        saved = (customers['Churn_Risk'] > 50).sum() - (new_risk > 50).sum()
        
        st.success(f"🔮 Prediction: Improving support by {improvement} points would save **{saved} customers** from churning.")
        
        # Visual Comparison
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(x=customers['Churn_Risk'], name='Current Risk'))
        fig_hist.add_trace(go.Histogram(x=new_risk, name='Projected Risk'))
        
        # FIX: Opacity is now applied to traces, NOT layout
        fig_hist.update_layout(barmode='overlay', title="Churn Risk Shift")
        fig_hist.update_traces(opacity=0.6) 
        
        st.plotly_chart(fig_hist, use_container_width=True)

if __name__ == "__main__":
    main()