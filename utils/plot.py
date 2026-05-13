import os

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm 
import plotly.graph_objects as go
from calibration_toolbox import reliability_diagram, confidence_histogram, class_wise_calibration_curve, calibration_error_decomposition

def plot_calibration_diagrams(probabilities, labels, plot_parent_directoty_path="logs/reliability_diagrams", plot_filename_suffix="plot.png", n_bins=15):
    """
    if plot_parent_directoty_path is passed, 
    create a subdirectory called "reliability_diagrams" inside it,
    and then put all the plots inside it.
    
    Example usage
    if epoch in [1, 10, 25, 50, 100] or epoch % 200 == 0 or epoch == num_epoch:
        # diagram_filename_suffix = f"_{model_name}_{dataset_name}_{num_classes}classes_{augmentation_name}_{date_string}_{epoch}"
        # Generate reliability diagrams etc
        plot_calibration_diagrams(probabilities, labels, plot_parent_directoty_path=folder path, plot_filename_suffix=diagram_filename_suffix, n_bins=num_bins_ece)
    """
    # ========== Plot and save reliability diagram =========
    plt.show = lambda *args, **kwargs: None  # Suppress plt.show() temporarily

    reliability_diagram(probabilities, labels, n_bins=n_bins)
    plot_filename = f"reliability_diagram"+plot_filename_suffix
    
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".png"), dpi=900, bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".ps"), bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".eps"), bbox_inches="tight")
    plt.close()
    # ========== Plot and save confidence histoagram ==========
    plt.show = lambda *args, **kwargs: None

    confidence_histogram(probabilities, labels, title="Confidence Distribution", n_bins=n_bins)

    plot_filename = f"confidence_histogram"+plot_filename_suffix
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".png"), dpi=900, bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".ps"), bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".eps"), bbox_inches="tight")
    plt.close()
    # ========== Plot and save classwise calibration curve ==========    
    plt.show = lambda *args, **kwargs: None

    class_wise_calibration_curve(probabilities, labels)

    plot_filename = f"classwise_calibration_curve"+plot_filename_suffix
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".png"), dpi=900, bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".ps"), bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".eps"), bbox_inches="tight")
    plt.close()
    # ========== Plot and save calibration error decomposition =========
    plt.show = lambda *args, **kwargs: None

    calibration_error_decomposition(probabilities, labels)

    plot_filename = f"calibration_error_decomposition"+plot_filename_suffix
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".png"), dpi=900, bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".ps"), bbox_inches="tight")
    plt.savefig(os.path.join(plot_parent_directoty_path, plot_filename+".eps"), bbox_inches="tight")
    plt.close()

def plot_metric_vs_epoch(
    df_1,
    df_2,
    metric_column_name,
    plot_file_name,
    label_df_1=None,
    label_df_2=None,
    plot_file_path=None,
    figure_title=None,
    font_path=None,
    font_size=10,
    dpi=600,
    file_format="png",
    line_thickness=1,
    marker_size=0.2
):
    """
    Plot a given metric vs. epochs for two datasets (with and without augmentation).

    Parameters
    ----------
    df_1 : pandas.DataFrame
        First dataframe containing 'Epoch' and metric column.
    df_2 : pandas.DataFrame
        Second dataframe containing 'Epoch' and metric column.
    metric_column_name : str
        Name of the metric column to plot (e.g., 'Accuracy', 'Loss').
    plot_file_name : str
        Name of the output plot file.
    plot_file_path : str, optional
        Directory path to save the plot. If None, saves in current directory.
    figure_title : str, optional
        Title of the figure. If None, defaults to "<metric> vs Epochs".
    font_path : str, optional
        Path to custom font file. Defaults to Times font path.
    font_size : int, optional
        Font size for labels and legend. Default is 10.
    dpi : int, optional
        Resolution of the saved figure. Default is 600.
    file_format : str, optional
        Format of the saved figure (e.g., 'pdf', 'png'). Default is 'png'.
    line_thickness : float, optional
        Thickness of the plotted lines. Default is 2.
    marker_size : int, optional
        Size of the plotted points (markers). Default is 1.
    """
    df_1 = df_1.copy()
    df_2 = df_2.copy()

    if os.path.exists(font_path):
        prop = fm.FontProperties(fname=font_path, size=font_size)
    else:
        prop = fm.FontProperties(family="Times New Roman", size=font_size)

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(
        df_1["Epoch"],
        df_1[metric_column_name],
        marker="o",
        color="blue",
        label=label_df_1,
        linewidth=line_thickness,
        markersize=marker_size
    )

    ax.plot(
        df_2["Epoch"],
        df_2[metric_column_name],
        marker="s",
        color="red",
        label=label_df_2,
        linewidth=line_thickness,
        markersize=marker_size
    )

    # Titles and labels (pass fontproperties explicitly)
    # ax.set_title(
    #     figure_title if figure_title else f"{metric_column_name} vs Epochs",
    #     fontproperties=prop,
    #     fontsize=font_size + 1
    # )
    ax.set_xlabel("Epochs", fontproperties=prop, fontsize=font_size)
    ax.set_ylabel(metric_column_name, fontproperties=prop, fontsize=font_size)

    ax.legend(prop=prop, fontsize=font_size)

    ax.grid(True, linestyle="--", linewidth=0.5)

    # if plot_file_path is passed, plot file in the passed path, otherwise plot in the current/working directory
    if plot_file_path:
        os.makedirs(plot_file_path, exist_ok=True)
        plot_file_full_path = os.path.join(plot_file_path, plot_file_name)
    else:
        plot_file_full_path = plot_file_name

    fig.savefig(
        plot_file_full_path,
        dpi=dpi,
        format=file_format,
        bbox_inches="tight"
    )

    plt.close(fig)


# plotly-based version; less possibility to modify the font type/size, file format etc
def plot_metric_vs_epoch_plotly(df_1, df_2, metric_column_name, plot_file_name, plot_file_path=None, figure_title=None):
    df_1 = df_1.copy()
    df_2 = df_2.copy()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df_1['Epoch'],
        y=df_1[metric_column_name],
        mode='lines+markers',
        name=f'Without Augmentation',
        marker=dict(color='blue'),
        hovertemplate=f'Epoch: %{{x}}<br>{metric_column_name}: %{{y}}<extra></extra>'
    ))

    fig.add_trace(go.Scatter(
        x=df_2['Epoch'],
        y=df_2[metric_column_name],
        mode='lines+markers',
        name=f'With Augmentation',
        marker=dict(color='red'),
        hovertemplate=f'Epoch: %{{x}}<br>{metric_column_name}: %{{y}}<extra></extra>'
    ))

    fig.update_layout(
        title=figure_title if figure_title else f'{metric_column_name} vs Epochs',
        xaxis_title='Epochs',
        yaxis_title=metric_column_name,
        hovermode='closest'
    )

    # if plot_file_path is passed, plot file in the passed path, otherwise plot in the current/working directory
    if plot_file_path:
        os.makedirs(plot_file_path, exist_ok=True)
        plot_file_full_path = os.path.join(plot_file_path, plot_file_name)
    else:
        plot_file_full_path = plot_file_name

    fig.write_image(plot_file_full_path) # Save the plot as a .png file