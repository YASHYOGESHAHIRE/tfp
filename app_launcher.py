import streamlit as st
import sys
import os

def main():
    """Launch either original or optimized conflict detection system"""
    st.set_page_config(
        page_title="Train Conflict Detection Launcher",
        page_icon="🚆",
        layout="wide"
    )
    
    st.title("🚆 Train Conflict Detection System Launcher")
    st.markdown("Choose between the original system or the optimized high-performance version")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Original System")
        st.markdown("""
        **Features:**
        - Complete conflict analysis
        - Detailed CSP resolution
        - Full data processing
        
        **Best for:**
        - Small datasets (<500 records)
        - Detailed analysis
        - Research purposes
        
        **Performance:**
        - Slower processing
        - Higher memory usage
        - May timeout on large data
        """)
        
        if st.button("Launch Original System", type="secondary", use_container_width=True):
            st.info("🔄 Launching original system...")
            try:
                from enhanced_conflict_system import create_enhanced_conflict_app
                create_enhanced_conflict_app()
            except Exception as e:
                st.error(f"Failed to launch original system: {e}")
    
    with col2:
        st.subheader("⚡ Optimized System")
        st.markdown("""
        **Features:**
        - Vectorized operations
        - Batch processing
        - Smart limits & pagination
        - Parallel processing
        
        **Best for:**
        - Large datasets (1000+ records)
        - Production use
        - Real-time analysis
        
        **Performance:**
        - 5-10x faster
        - Lower memory usage
        - Handles big data efficiently
        """)
        
        if st.button("Launch Optimized System", type="primary", use_container_width=True):
            st.info("⚡ Launching optimized system...")
            try:
                from optimized_conflict_system import create_optimized_conflict_app
                create_optimized_conflict_app()
            except Exception as e:
                st.error(f"Failed to launch optimized system: {e}")
    
    st.markdown("---")
    
    # Performance comparison section
    st.subheader("📈 Performance Comparison")
    
    if st.button("Run Performance Benchmark", use_container_width=True):
        st.info("🚀 Running performance comparison...")
        
        # Create a placeholder for the output
        output_placeholder = st.empty()
        
        try:
            # Capture the output from the benchmark
            import subprocess
            import sys
            
            result = subprocess.run([
                sys.executable, "performance_comparison.py"
            ], capture_output=True, text=True, cwd=os.getcwd())
            
            if result.returncode == 0:
                st.success("✅ Benchmark completed!")
                st.code(result.stdout, language="text")
            else:
                st.error("❌ Benchmark failed!")
                st.code(result.stderr, language="text")
                
        except Exception as e:
            st.error(f"Failed to run benchmark: {e}")
    
    # Usage recommendations
    st.markdown("---")
    st.subheader("💡 Usage Recommendations")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **Small Data (< 500 records)**
        - Use Original System
        - Full analysis available
        - Detailed insights
        """)
    
    with col2:
        st.markdown("""
        **Medium Data (500-2000 records)**
        - Use Optimized System
        - Set limits appropriately
        - Monitor performance
        """)
    
    with col3:
        st.markdown("""
        **Large Data (> 2000 records)**
        - Use Optimized System only
        - Enable pagination
        - Use batch processing
        """)

if __name__ == "__main__":
    main()
