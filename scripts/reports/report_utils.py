"""
Report Generation Utilities
============================

Shared functions for generating PDF reports across all analyses.
"""

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
import textwrap


def add_title_page(pdf, title, subtitle, key_questions, date="February 2026"):
    """Create a professional title page."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor('white')
    
    # Title
    fig.text(0.5, 0.72, title, 
             ha='center', va='center', fontsize=24, fontweight='bold')
    
    # Subtitle
    fig.text(0.5, 0.64, subtitle, 
             ha='center', va='center', fontsize=18, fontweight='bold', color='#444444')
    
    # Decorative line
    ax = fig.add_axes([0.2, 0.58, 0.6, 0.01])
    ax.axhline(0.5, color='#4472C4', linewidth=3)
    ax.axis('off')
    
    # Key questions box
    questions_text = "Key Questions Addressed:\n\n" + "\n".join([f"• {q}" for q in key_questions])
    fig.text(0.5, 0.38, questions_text, ha='center', va='center', fontsize=11,
             family='sans-serif', bbox=dict(boxstyle='round', facecolor='#f0f0f0', 
                                            edgecolor='#cccccc', alpha=0.9),
             multialignment='left', linespacing=1.5)
    
    # Date
    fig.text(0.5, 0.08, date, ha='center', va='center', fontsize=11, color='gray')
    
    plt.axis('off')
    pdf.savefig(fig, bbox_inches='tight', dpi=300)
    plt.close()


def add_methods_page(pdf, title, content, page_num=None):
    """Add a methods description page."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor('white')
    
    # Title
    fig.text(0.5, 0.95, title, ha='center', va='top', fontsize=16, fontweight='bold')
    
    # Content
    fig.text(0.08, 0.88, content, ha='left', va='top', fontsize=9.5,
             wrap=True, family='monospace', linespacing=1.4,
             transform=fig.transFigure)
    
    # Page number
    if page_num:
        fig.text(0.95, 0.02, f'{page_num}', ha='right', va='bottom', fontsize=9, color='gray')
    
    plt.axis('off')
    pdf.savefig(fig, bbox_inches='tight', dpi=300)
    plt.close()


def add_figure_page(pdf, image_path, title, prediction, interpretation, page_num=None):
    """
    Add a page with figure, prediction, and interpretation.
    
    Parameters:
    -----------
    pdf : PdfPages object
    image_path : Path to the figure image
    title : Figure title
    prediction : What we expected to see (theory)
    interpretation : What we actually observed and what it means
    page_num : Optional page number
    """
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor('white')
    
    # Title at top
    fig.text(0.5, 0.97, title, ha='center', va='top', fontsize=14, fontweight='bold')
    
    # Load and display image
    if image_path.exists():
        img = mpimg.imread(str(image_path))
        ax = fig.add_axes([0.03, 0.32, 0.94, 0.62])  # [left, bottom, width, height]
        ax.imshow(img)
        ax.axis('off')
    else:
        ax = fig.add_axes([0.03, 0.32, 0.94, 0.62])
        ax.text(0.5, 0.5, f'Figure not found:\n{image_path.name}', 
                ha='center', va='center', fontsize=12, color='red')
        ax.set_facecolor('#fff0f0')
        ax.axis('off')
    
    # Prediction box (left side)
    pred_text = f"PREDICTION:\n{prediction}"
    fig.text(0.03, 0.28, pred_text, ha='left', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='#e6f3ff', edgecolor='#4472C4', alpha=0.9),
             multialignment='left', family='sans-serif', wrap=True,
             transform=fig.transFigure)
    
    # Interpretation box (spanning bottom)
    interp_text = f"INTERPRETATION:\n{interpretation}"
    
    # Create text box
    fig.text(0.03, 0.15, interp_text, ha='left', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='#ffffee', edgecolor='#c0a000', alpha=0.9),
             multialignment='left', family='sans-serif', wrap=True,
             transform=fig.transFigure)
    
    # Page number
    if page_num:
        fig.text(0.95, 0.02, f'{page_num}', ha='right', va='bottom', fontsize=9, color='gray')
    
    pdf.savefig(fig, bbox_inches='tight', dpi=300)
    plt.close()


def add_figure_page_simple(pdf, image_path, title, interpretation, page_num=None):
    """Add a simpler page with just figure and interpretation (no prediction)."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor('white')
    
    # Title at top
    fig.text(0.5, 0.97, title, ha='center', va='top', fontsize=14, fontweight='bold')
    
    # Load and display image
    if image_path.exists():
        img = mpimg.imread(str(image_path))
        ax = fig.add_axes([0.03, 0.25, 0.94, 0.68])
        ax.imshow(img)
        ax.axis('off')
    else:
        ax = fig.add_axes([0.03, 0.25, 0.94, 0.68])
        ax.text(0.5, 0.5, f'Figure not found:\n{image_path.name}', 
                ha='center', va='center', fontsize=12, color='red')
        ax.set_facecolor('#fff0f0')
        ax.axis('off')
    
    # Interpretation box at bottom
    fig.text(0.03, 0.20, interpretation, ha='left', va='top', fontsize=9.5,
             bbox=dict(boxstyle='round', facecolor='#f5f5f5', edgecolor='#888888', alpha=0.9),
             multialignment='left', family='sans-serif', wrap=True,
             transform=fig.transFigure)
    
    # Page number
    if page_num:
        fig.text(0.95, 0.02, f'{page_num}', ha='right', va='bottom', fontsize=9, color='gray')
    
    pdf.savefig(fig, bbox_inches='tight', dpi=300)
    plt.close()


def add_summary_table(pdf, title, table_data, takeaway_text, page_num=None):
    """
    Add a summary table page.
    
    Parameters:
    -----------
    table_data : list of lists
        First row is headers, subsequent rows are data
    takeaway_text : str
        Key takeaway message
    """
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor('white')
    
    fig.text(0.5, 0.95, title, ha='center', va='top', fontsize=16, fontweight='bold')
    
    # Create table
    ax = fig.add_axes([0.05, 0.35, 0.90, 0.55])
    ax.axis('off')
    
    n_cols = len(table_data[0])
    col_widths = [1.0 / n_cols] * n_cols
    
    table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                     cellLoc='center', loc='center',
                     colWidths=col_widths)
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    
    # Style header
    for i in range(n_cols):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    # Alternate row colors and style checkmarks
    for i in range(1, len(table_data)):
        for j in range(n_cols):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#D6DCE5')
            # Check for status column with checkmarks
            cell_text = str(table_data[i][j])
            if '✓' in cell_text:
                table[(i, j)].set_text_props(color='green', fontweight='bold')
            elif '✗' in cell_text:
                table[(i, j)].set_text_props(color='red', fontweight='bold')
    
    # Takeaway box
    fig.text(0.5, 0.18, takeaway_text, ha='center', va='top', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='#e6ffe6', edgecolor='#27ae60', alpha=0.9),
             style='italic', multialignment='center')
    
    if page_num:
        fig.text(0.95, 0.02, f'{page_num}', ha='right', va='bottom', fontsize=9, color='gray')
    
    pdf.savefig(fig, bbox_inches='tight', dpi=300)
    plt.close()


def add_conclusions_page(pdf, title, conclusions, page_num=None):
    """Add a conclusions page with bullet points."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor('white')
    
    fig.text(0.5, 0.92, title, ha='center', va='top', fontsize=18, fontweight='bold')
    
    # Format conclusions
    conclusions_text = "\n\n".join([f"✓  {c}" for c in conclusions])
    
    fig.text(0.10, 0.82, conclusions_text, ha='left', va='top', fontsize=12,
             family='sans-serif', linespacing=2.0,
             transform=fig.transFigure)
    
    if page_num:
        fig.text(0.95, 0.02, f'{page_num}', ha='right', va='bottom', fontsize=9, color='gray')
    
    plt.axis('off')
    pdf.savefig(fig, bbox_inches='tight', dpi=300)
    plt.close()


def add_text_page(pdf, title, content, page_num=None):
    """Add a general text page."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor('white')
    
    fig.text(0.5, 0.95, title, ha='center', va='top', fontsize=16, fontweight='bold')
    
    fig.text(0.08, 0.88, content, ha='left', va='top', fontsize=10,
             wrap=True, family='sans-serif', linespacing=1.5,
             transform=fig.transFigure)
    
    if page_num:
        fig.text(0.95, 0.02, f'{page_num}', ha='right', va='bottom', fontsize=9, color='gray')
    
    plt.axis('off')
    pdf.savefig(fig, bbox_inches='tight', dpi=300)
    plt.close()


def wrap_text(text, width=80):
    """Wrap text to specified width."""
    return "\n".join(textwrap.wrap(text, width=width))
