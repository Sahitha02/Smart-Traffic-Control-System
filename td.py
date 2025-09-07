import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pickle
import numpy as np
import cv2
import tempfile
import time
from typing import Dict, Any


class TrafficVisualizationDashboard:
    def __init__(self):
        # Configure Streamlit page with a professional, wide layout
        st.set_page_config(
            page_title="Traffic Analysis Dashboard",
            page_icon="🚦",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        # Initialize session state variables
        self.initialize_session_state()

        # Create the main dashboard layout
        self.create_dashboard()

    def initialize_session_state(self):
        # Initialize traffic data storage
        if 'traffic_data' not in st.session_state:
            st.session_state.traffic_data = None

        # Initialize timeframe selection
        if 'selected_timeframe' not in st.session_state:
            st.session_state.selected_timeframe = 'All'

        # Initialize density threshold for congestion
        if 'density_threshold' not in st.session_state:
            st.session_state.density_threshold = 0.7

        # Initialize video storage
        if 'traffic_video' not in st.session_state:
            st.session_state.traffic_video = None

        # Initialize traffic signals state
        if 'traffic_signals' not in st.session_state:
            st.session_state.traffic_signals = {
                'north_south': 'green',
                'east_west': 'red'
            }

        # Initialize signal timer
        if 'signal_timer' not in st.session_state:
            st.session_state.signal_timer = time.time()

        # Initialize signal timing parameters
        if 'min_green_time' not in st.session_state:
            st.session_state.min_green_time = 10

        if 'max_green_time' not in st.session_state:
            st.session_state.max_green_time = 60

    def load_traffic_data(self, uploaded_file) -> bool:
        try:
            # Load the pickle file
            traffic_results = pickle.load(uploaded_file)
            st.session_state.traffic_data = traffic_results
            return True
        except Exception as e:
            st.error(f"Error loading traffic data: {str(e)}")
            return False

    def load_traffic_video(self, uploaded_video_file) -> bool:
        try:
            # Create a temporary file to save the uploaded video
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_video_file.read())
                st.session_state.traffic_video = tmp_file.name
            return True
        except Exception as e:
            st.error(f"Error loading video: {str(e)}")
            return False

    def update_traffic_signals(self):
        current_time = time.time()
        min_green_time = st.session_state.min_green_time

        # Check if it's time to switch signals
        if current_time - st.session_state.signal_timer >= min_green_time:
            # Toggle signals
            if st.session_state.traffic_signals['north_south'] == 'green':
                st.session_state.traffic_signals['north_south'] = 'red'
                st.session_state.traffic_signals['east_west'] = 'green'
            else:
                st.session_state.traffic_signals['north_south'] = 'green'
                st.session_state.traffic_signals['east_west'] = 'red'

            # Reset the timer
            st.session_state.signal_timer = current_time

    def create_dashboard(self):
        # Create sidebar for data loading and controls
        self.create_sidebar()

        # Update traffic signals
        self.update_traffic_signals()

        # Only show the dashboard if traffic data is loaded
        if st.session_state.traffic_data is not None:
            self.show_dashboard_content()

    def create_sidebar(self):
        st.sidebar.title("Traffic Analysis Controls")

        # Pickle file uploader for traffic data
        uploaded_file = st.sidebar.file_uploader(
            "Upload Traffic Results File",
            type=['pkl']
        )

        if uploaded_file is not None:
            if self.load_traffic_data(uploaded_file):
                st.sidebar.success("Data loaded successfully!")

        # Video file uploader
        uploaded_video = st.sidebar.file_uploader(
            "Upload Traffic Video",
            type=['mp4', 'avi', 'mov']
        )

        if uploaded_video is not None:
            if self.load_traffic_video(uploaded_video):
                st.sidebar.success("Video loaded successfully!")

        # Analysis settings
        st.sidebar.header("Analysis Settings")

        # Congestion threshold slider
        st.session_state.density_threshold = st.sidebar.slider(
            "Congestion Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.1,
            help="Traffic density threshold for congestion classification"
        )

        # Traffic signal controls
        st.sidebar.header("Traffic Signal Controls")
        st.sidebar.number_input(
            "Min Green Time (s)",
            min_value=5,
            max_value=60,
            value=10,
            key="min_green_time"
        )
        st.sidebar.number_input(
            "Max Green Time (s)",
            min_value=30,
            max_value=180,
            value=60,
            key="max_green_time"
        )

        # Display current signal status
        st.sidebar.header("Current Signal Status")
        st.sidebar.write(
            f"North-South Signal: {st.session_state.traffic_signals['north_south'].upper()}"
        )
        st.sidebar.write(
            f"East-West Signal: {st.session_state.traffic_signals['east_west'].upper()}"
        )

    def show_signal_status(self):
        st.header("Traffic Signal Status")

        # Get the current signal states
        ns_status = st.session_state.traffic_signals['north_south']
        ew_status = st.session_state.traffic_signals['east_west']

        # Calculate remaining time for signal change
        remaining_time = max(
            0,
            st.session_state.min_green_time - (time.time() - st.session_state.signal_timer)
        )

        # Display the status in one column
        st.write(f"**North-South Signal:** {'🟢 Green' if ns_status == 'green' else '🔴 Red'}")
        st.write(f"**East-West Signal:** {'🟢 Green' if ew_status == 'green' else '🔴 Red'}")
        st.write(f"**Time Until Signal Change:** {remaining_time:.1f} seconds")

    def show_dashboard_content(self):
        st.title("🚦 Traffic Analysis Dashboard")

        # Extract traffic data
        data = st.session_state.traffic_data

        # Create video and analysis columns
        video_col, analysis_col = st.columns([2, 1])

        with video_col:
            # Display the uploaded video
            if st.session_state.traffic_video:
                st.video(st.session_state.traffic_video)

        with analysis_col:
            # Display traffic signal status
            self.show_signal_status()

        self.show_key_metrics(data)

        # Create two columns for charts
        col1, col2 = st.columns([3, 2])

        with col1:
            self.show_density_analysis(data)

        with col2:
            self.show_vehicle_distribution(data)

        # Additional detailed analysis
        st.header("Detailed Analysis")
        self.show_detailed_analysis(data)

    def show_key_metrics(self, data: Dict[str, Any]):
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                label="Average Traffic Density",
                value=f"{data['average_density']:.2%}",
                help="Average traffic density across all measurements"
            )

        with col2:
            st.metric(
                label="Total Vehicles",
                value=f"{data['total_vehicle_count']:,}",
                help="Total number of vehicles detected"
            )

        with col3:
            congestion_rate = (
                data['average_density'] > st.session_state.density_threshold
            )
            st.metric(
                label="Congestion Status",
                value="High" if congestion_rate else "Normal",
                delta="Above Threshold" if congestion_rate else "Below Threshold",
                delta_color="inverse"
            )

        with col4:
            most_common_vehicle = max(
                data['vehicle_type_summary'].items(),
                key=lambda x: x[1]
            )[0]
            st.metric(
                label="Most Common Vehicle",
                value=most_common_vehicle.title(),
                help="Most frequently detected vehicle type"
            )

    def show_density_analysis(self, data: Dict[str, Any]):
        st.subheader("Traffic Density Analysis")

        # Create a line chart for density trend
        density_fig = go.Figure()

        density_fig.add_trace(
            go.Scatter(
                y=[data['average_density']] * 2,
                line=dict(color="red", dash="dash"),
                name="Average Density"
            )
        )

        density_fig.add_trace(
            go.Scatter(
                y=[st.session_state.density_threshold] * 2,
                line=dict(color="yellow", dash="dash"),
                name="Congestion Threshold"
            )
        )

        density_fig.update_layout(
            title="Traffic Density Trend",
            xaxis_title="Time",
            yaxis_title="Density",
            height=400
        )

        st.plotly_chart(density_fig, use_container_width=True)

    def show_vehicle_distribution(self, data: Dict[str, Any]):
        st.subheader("Vehicle Type Distribution")

        # Create pie chart for vehicle distribution
        vehicle_dist = data['vehicle_type_summary']

        fig = px.pie(
            values=list(vehicle_dist.values()),
            names=[k.title() for k in vehicle_dist.keys()],
            title="Vehicle Type Distribution"
        )

        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400)

        st.plotly_chart(fig, use_container_width=True)

    def show_detailed_analysis(self, data: Dict[str, Any]):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Vehicle Type Breakdown")

            # Create a detailed table of vehicle types
            vehicle_df = pd.DataFrame(
                data['vehicle_type_summary'].items(),
                columns=['Vehicle Type', 'Count']
            )
            vehicle_df['Percentage'] = (
                vehicle_df['Count'] / vehicle_df['Count'].sum() * 100
            )
            vehicle_df['Vehicle Type'] = vehicle_df['Vehicle Type'].str.title()

            st.dataframe(
                vehicle_df.style.format({
                    'Count': '{:,}',
                    'Percentage': '{:.1f}%'
                }),
                use_container_width=True
            )

        with col2:
            st.subheader("Traffic Conditions Summary")

            # Calculate and display various metrics
            metrics = {
                "Peak Density": f"{data['average_density']:.2%}",
                "Total Observation Time": "Based on available data",
                "Congestion Threshold": f"{st.session_state.density_threshold:.1%}",
                "Traffic Flow Status": (
                    "Heavy" if data['average_density'] > st.session_state.density_threshold
                    else "Normal"
                )
            }

            for metric, value in metrics.items():
                st.write(f"**{metric}:** {value}")


def main():
    """
    Main function to run the Traffic Visualization Dashboard
    """
    dashboard = TrafficVisualizationDashboard()


if __name__ == "__main__":
    main()
