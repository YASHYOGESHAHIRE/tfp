import time
import pandas as pd
import numpy as np
from enhanced_conflict_system import EnhancedConflictDetectionSystem
from optimized_conflict_system import OptimizedConflictDetectionSystem
from data_utils import load_train_data, process_dataframe

def benchmark_systems():
    """Compare performance between original and optimized systems"""
    print("🚀 Performance Comparison: Original vs Optimized System")
    print("=" * 60)
    
    # Load test data
    CSV_PATH = "processed_train_data.csv"
    df, df_error = load_train_data(CSV_PATH)
    if df_error:
        print(f"Error loading data: {df_error}")
        return
    
    processed_df = process_dataframe(df.copy())
    if processed_df is None:
        print("Failed to process data")
        return
    
    # Test with different data sizes
    test_sizes = [100, 500, 1000]
    
    for size in test_sizes:
        print(f"\n📊 Testing with {size} records")
        print("-" * 40)
        
        test_df = processed_df.head(size)
        
        # Test Original System
        print("🔄 Testing Original System...")
        original_system = EnhancedConflictDetectionSystem()
        
        start_time = time.time()
        try:
            # Delay prediction
            df_pred_orig = original_system.predict_train_delays(test_df.copy())
            pred_time_orig = time.time() - start_time
            
            # Conflict detection (limit to prevent timeout)
            start_time = time.time()
            conflicts_orig = original_system.detect_predicted_conflicts(df_pred_orig, 30)
            conflict_time_orig = time.time() - start_time
            
            # Limit conflicts for resolution to prevent timeout
            conflicts_to_resolve = conflicts_orig[:10] if len(conflicts_orig) > 10 else conflicts_orig
            
            start_time = time.time()
            solutions_orig = original_system.resolve_conflicts_with_csp(conflicts_to_resolve)
            resolution_time_orig = time.time() - start_time
            
            total_time_orig = pred_time_orig + conflict_time_orig + resolution_time_orig
            
        except Exception as e:
            print(f"❌ Original system failed: {e}")
            pred_time_orig = conflict_time_orig = resolution_time_orig = total_time_orig = float('inf')
            conflicts_orig = []
            solutions_orig = {}
        
        # Test Optimized System
        print("⚡ Testing Optimized System...")
        optimized_system = OptimizedConflictDetectionSystem()
        
        start_time = time.time()
        try:
            # Delay prediction
            df_pred_opt = optimized_system.predict_train_delays_vectorized(test_df.copy())
            pred_time_opt = time.time() - start_time
            
            # Conflict detection
            start_time = time.time()
            conflicts_opt = optimized_system.detect_conflicts_optimized(df_pred_opt, 30, 50)
            conflict_time_opt = time.time() - start_time
            
            # Conflict resolution
            start_time = time.time()
            solutions_opt = optimized_system.resolve_conflicts_batch(conflicts_opt, 25)
            resolution_time_opt = time.time() - start_time
            
            total_time_opt = pred_time_opt + conflict_time_opt + resolution_time_opt
            
        except Exception as e:
            print(f"❌ Optimized system failed: {e}")
            pred_time_opt = conflict_time_opt = resolution_time_opt = total_time_opt = float('inf')
            conflicts_opt = []
            solutions_opt = {}
        
        # Results comparison
        print(f"\n📈 Results for {size} records:")
        print(f"{'Metric':<25} {'Original':<15} {'Optimized':<15} {'Improvement':<15}")
        print("-" * 70)
        
        # Prediction time
        if pred_time_orig != float('inf') and pred_time_opt != float('inf'):
            pred_improvement = f"{(pred_time_orig/pred_time_opt):.1f}x faster"
        else:
            pred_improvement = "N/A"
        print(f"{'Prediction Time':<25} {pred_time_orig:<15.2f} {pred_time_opt:<15.2f} {pred_improvement:<15}")
        
        # Conflict detection time
        if conflict_time_orig != float('inf') and conflict_time_opt != float('inf'):
            conflict_improvement = f"{(conflict_time_orig/conflict_time_opt):.1f}x faster"
        else:
            conflict_improvement = "N/A"
        print(f"{'Conflict Detection':<25} {conflict_time_orig:<15.2f} {conflict_time_opt:<15.2f} {conflict_improvement:<15}")
        
        # Resolution time
        if resolution_time_orig != float('inf') and resolution_time_opt != float('inf'):
            resolution_improvement = f"{(resolution_time_orig/resolution_time_opt):.1f}x faster"
        else:
            resolution_improvement = "N/A"
        print(f"{'Resolution Time':<25} {resolution_time_orig:<15.2f} {resolution_time_opt:<15.2f} {resolution_improvement:<15}")
        
        # Total time
        if total_time_orig != float('inf') and total_time_opt != float('inf'):
            total_improvement = f"{(total_time_orig/total_time_opt):.1f}x faster"
        else:
            total_improvement = "N/A"
        print(f"{'Total Time':<25} {total_time_orig:<15.2f} {total_time_opt:<15.2f} {total_improvement:<15}")
        
        # Conflicts found
        print(f"{'Conflicts Found':<25} {len(conflicts_orig):<15} {len(conflicts_opt):<15} {'Limited output':<15}")
        
        # Solutions generated
        print(f"{'Solutions Generated':<25} {len(solutions_orig):<15} {len(solutions_opt):<15} {'Batch processed':<15}")

def memory_usage_comparison():
    """Compare memory usage between systems"""
    print("\n💾 Memory Usage Analysis")
    print("=" * 40)
    
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    
    # Baseline memory
    baseline_memory = process.memory_info().rss / 1024 / 1024  # MB
    print(f"Baseline memory: {baseline_memory:.1f} MB")
    
    # Load data
    CSV_PATH = "processed_train_data.csv"
    df, _ = load_train_data(CSV_PATH)
    processed_df = process_dataframe(df.copy())
    test_df = processed_df.head(1000)
    
    # Test original system memory
    print("\n🔄 Original System Memory Usage:")
    original_system = EnhancedConflictDetectionSystem()
    
    before_memory = process.memory_info().rss / 1024 / 1024
    try:
        df_pred = original_system.predict_train_delays(test_df.copy())
        conflicts = original_system.detect_predicted_conflicts(df_pred, 30)
        after_memory = process.memory_info().rss / 1024 / 1024
        original_memory_used = after_memory - before_memory
        print(f"Memory used: {original_memory_used:.1f} MB")
    except Exception as e:
        print(f"Failed to measure: {e}")
        original_memory_used = 0
    
    # Test optimized system memory
    print("\n⚡ Optimized System Memory Usage:")
    optimized_system = OptimizedConflictDetectionSystem()
    
    before_memory = process.memory_info().rss / 1024 / 1024
    try:
        df_pred = optimized_system.predict_train_delays_vectorized(test_df.copy())
        conflicts = optimized_system.detect_conflicts_optimized(df_pred, 30, 50)
        after_memory = process.memory_info().rss / 1024 / 1024
        optimized_memory_used = after_memory - before_memory
        print(f"Memory used: {optimized_memory_used:.1f} MB")
        
        if original_memory_used > 0:
            memory_improvement = original_memory_used / optimized_memory_used if optimized_memory_used > 0 else "Much better"
            print(f"Memory improvement: {memory_improvement:.1f}x less memory" if isinstance(memory_improvement, float) else memory_improvement)
    except Exception as e:
        print(f"Failed to measure: {e}")

def scalability_test():
    """Test system scalability with increasing data sizes"""
    print("\n📈 Scalability Test")
    print("=" * 30)
    
    CSV_PATH = "processed_train_data.csv"
    df, _ = load_train_data(CSV_PATH)
    processed_df = process_dataframe(df.copy())
    
    optimized_system = OptimizedConflictDetectionSystem()
    
    sizes = [100, 500, 1000, 2000, 5000]
    
    print(f"{'Size':<10} {'Pred Time':<12} {'Conflict Time':<15} {'Total Time':<12} {'Conflicts':<10}")
    print("-" * 65)
    
    for size in sizes:
        if size > len(processed_df):
            break
            
        test_df = processed_df.head(size)
        
        try:
            # Prediction
            start_time = time.time()
            df_pred = optimized_system.predict_train_delays_vectorized(test_df.copy())
            pred_time = time.time() - start_time
            
            # Conflict detection
            start_time = time.time()
            conflicts = optimized_system.detect_conflicts_optimized(df_pred, 30, 100)
            conflict_time = time.time() - start_time
            
            total_time = pred_time + conflict_time
            
            print(f"{size:<10} {pred_time:<12.2f} {conflict_time:<15.2f} {total_time:<12.2f} {len(conflicts):<10}")
            
        except Exception as e:
            print(f"{size:<10} {'Error':<12} {'Error':<15} {'Error':<12} {'Error':<10}")

if __name__ == "__main__":
    print("🚀 Starting Performance Analysis...")
    
    try:
        benchmark_systems()
        memory_usage_comparison()
        scalability_test()
        
        print("\n✅ Performance analysis completed!")
        print("\n📋 Key Improvements in Optimized System:")
        print("• Vectorized operations instead of loops")
        print("• Batch processing with limits")
        print("• Parallel processing for stations")
        print("• Caching for repeated calculations")
        print("• Early stopping mechanisms")
        print("• Pagination in web interface")
        print("• Memory-efficient data structures")
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
