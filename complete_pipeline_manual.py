#!/usr/bin/env python3
"""
Manual execution of DAG functions for Isan Traditional Music MIR Dataset

Runs the metadata generation and progress update functions manually
since Airflow is not available in this environment.
"""

import os
import sys
import json
import pandas as pd
from datetime import datetime
import logging

# Add scripts to path
sys.path.append('/home/user/webapp/scripts')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_metadata_manual():
    """Generate metadata for processed files (manual version of DAG function)."""
    logger.info("Generating metadata...")
    
    try:
        from validation.quality_checker import QualityChecker
        
        quality_checker = QualityChecker()
        metadata_rows = []
        
        for instrument in ['phin', 'khaen', 'ensemble']:
            processed_dir = f'/home/user/webapp/data/processed/{instrument}'
            
            if os.path.exists(processed_dir):
                for filename in os.listdir(processed_dir):
                    if filename.endswith('.wav'):
                        filepath = os.path.join(processed_dir, filename)
                        
                        # Get audio properties
                        audio_info = quality_checker.get_audio_info(filepath)
                        
                        metadata_rows.append({
                            'file_id': filename.replace('.wav', ''),
                            'instrument': instrument,
                            'filename': filename,
                            'filepath': filepath,
                            'duration': audio_info.get('duration', 0),
                            'sample_rate': audio_info.get('sample_rate', 22050),
                            'bit_depth': audio_info.get('bit_depth', 16),
                            'channels': audio_info.get('channels', 1),
                            'loudness_lufs': audio_info.get('loudness', -23.0),
                            'file_size': os.path.getsize(filepath),
                            'recording_date': datetime.now().strftime('%Y-%m-%d'),
                            'quality_score': audio_info.get('quality_score', 0.0)
                        })
        
        # Save metadata
        metadata_df = pd.DataFrame(metadata_rows)
        metadata_path = '/home/user/webapp/metadata/metadata.csv'
        
        if os.path.exists(metadata_path):
            existing_df = pd.read_csv(metadata_path)
            metadata_df = pd.concat([existing_df, metadata_df]).drop_duplicates(subset=['file_id'])
        
        metadata_df.to_csv(metadata_path, index=False)
        logger.info(f"✓ Metadata saved: {len(metadata_df)} files")
        
        return f"Metadata generated for {len(metadata_df)} files"
        
    except Exception as e:
        logger.error(f"Error generating metadata: {e}")
        return f"Error: {str(e)}"

def update_progress_manual():
    """Update project progress statistics (manual version of DAG function)."""
    logger.info("Updating progress statistics...")
    
    try:
        # Count files in each directory
        stats = {
            'timestamp': datetime.now().isoformat(),
            'raw_files': {},
            'processed_files': {},
            'features_extracted': {},
            'total_files': 0
        }
        
        for instrument in ['phin', 'khaen', 'ensemble']:
            # Count raw files
            raw_dir = f'/home/user/webapp/data/raw/{instrument}'
            if os.path.exists(raw_dir):
                raw_count = len([f for f in os.listdir(raw_dir) if f.endswith('.wav')])
                stats['raw_files'][instrument] = raw_count
            
            # Count processed files
            processed_dir = f'/home/user/webapp/data/processed/{instrument}'
            if os.path.exists(processed_dir):
                processed_count = len([f for f in os.listdir(processed_dir) if f.endswith('.wav')])
                stats['processed_files'][instrument] = processed_count
            
            # Count features
            features_dir = f'/home/user/webapp/data/features/{instrument}'
            if os.path.exists(features_dir):
                feature_count = len([f for f in os.listdir(features_dir) if f.endswith('.npz')])
                stats['features_extracted'][instrument] = feature_count
        
        # Calculate totals
        stats['total_raw'] = sum(stats['raw_files'].values())
        stats['total_processed'] = sum(stats['processed_files'].values())
        stats['total_features'] = sum(stats['features_extracted'].values())
        
        # Save progress
        progress_path = '/home/user/webapp/metadata/progress_stats.json'
        with open(progress_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"✓ Progress updated: {stats['total_raw']} raw, {stats['total_processed']} processed, {stats['total_features']} features")
        
        return stats
        
    except Exception as e:
        logger.error(f"Error updating progress: {e}")
        return {"error": str(e)}

def main():
    """Run the manual pipeline completion."""
    logger.info("Running manual completion of Isan Traditional Music MIR Dataset pipeline")
    logger.info("=" * 70)
    
    # Generate metadata
    metadata_result = generate_metadata_manual()
    logger.info(f"Metadata generation: {metadata_result}")
    
    # Update progress
    progress_result = update_progress_manual()
    if isinstance(progress_result, dict) and 'error' not in progress_result:
        logger.info(f"Progress update completed successfully")
        logger.info(f"Raw files: {progress_result['total_raw']}")
        logger.info(f"Processed files: {progress_result['total_processed']}")
        logger.info(f"Features extracted: {progress_result['total_features']}")
    else:
        logger.error(f"Progress update failed: {progress_result}")
    
    logger.info("\n" + "=" * 70)
    logger.info("Manual pipeline completion finished!")
    
    # Show final statistics
    if isinstance(progress_result, dict) and 'error' not in progress_result:
        logger.info("\nFINAL STATISTICS:")
        logger.info(f"Raw audio files: {progress_result['total_raw']}")
        logger.info(f"Processed audio files: {progress_result['total_processed']}")
        logger.info(f"Feature files: {progress_result['total_features']}")
        logger.info(f"Instruments: {list(progress_result['raw_files'].keys())}")

if __name__ == "__main__":
    main()