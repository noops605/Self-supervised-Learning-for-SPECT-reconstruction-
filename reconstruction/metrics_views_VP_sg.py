import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
import SimpleITK as sitk
from pathlib import Path
import pandas as pd
from reconstruction.metric_extract_VP_sg import global_metrics, local_metrics


DATA_PATH = '/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/test.h5'
IMG_PATH = ['/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images/Runet_Runet_MSE_60_5_VP_sg',
            '/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images/Runet_Runet_MSE_6050_VP_sg_overfitted_',
            '/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images/Runet_Runet_MSE_6020_VP_sg_overfitted_']
NET_NAME = [ 'Runet_Runet_MSE','Runet_Runet_MSE_50','Runet_Runet_MSE_20']

def global_metric_table(DATA_PATH, IMG_PATH, NET_NAME): 
    #Generating the table of choosen Data reconstruction compare to Osem reconstruction

    global_dict_data = []

    for k in range (len(IMG_PATH)) :
        global_dict_data.append(global_metrics(DATA_PATH = DATA_PATH, IMG_PATH = IMG_PATH[k], NET_NAME=NET_NAME[k]))
    global_dict_RM = global_metrics(DATA_PATH = DATA_PATH, IMG_PATH = None, NET_NAME=None, RM = True)

    reconstructor_list = NET_NAME + ['RM']
    metric_list = ['PSNR', 'NRMSE', 'NMAE']

    n_metrics = len(metric_list)
    n_recon = len(reconstructor_list)


    L_metric_dataframe = []
    L_recon_dataframe = []

    for metric in metric_list:
        for recon in reconstructor_list:
            L_metric_dataframe.append(metric)
            L_recon_dataframe.append(recon)


    metric_values = []
    for metric in metric_list:
        for i, recon in enumerate(reconstructor_list):
            if recon == 'RM':
                metric_values.append(float(torch.mean(global_dict_RM['RM_' + metric])))
            else:
                metric_values.append(float(torch.mean(global_dict_data[i][recon + '_' + metric])))

            


    dataframe_global_dict = { 'metric' : L_metric_dataframe,
                            'reconstructor' : L_recon_dataframe,
                            'values' : metric_values}

    df = pd.DataFrame(dataframe_global_dict)
    table = df.pivot_table(index='metric',
                        columns='reconstructor',
                        values='values')
    return table

print(global_metric_table(DATA_PATH, IMG_PATH, NET_NAME))





def local_metric_table(DATA_PATH, IMG_PATH, NET_NAME): 
    #Generating the table of choosen Data reconstruction compare to Osem reconstruction

    local_dict_data = []
    for k in range (len(IMG_PATH)) :
        local_dict_data.append(local_metrics(DATA_PATH = DATA_PATH, IMG_PATH = IMG_PATH[k], NET_NAME=NET_NAME[k]))
    local_dict_RM = local_metrics(DATA_PATH = DATA_PATH, IMG_PATH = None, NET_NAME=None,  RM = True)
    
    reconstructor_list = NET_NAME + ['RM']
    organ_list = ['liver', 'kidney', 'spleen', 'gallbladder']
    metric_list = ['VAA', 'RC']
    table_list = []

    for metric in metric_list:

        L_recon_dataframe = []
        L_organ_dataframe = []

        for recon in reconstructor_list:
            for organ in organ_list:
                L_recon_dataframe.append(recon)
                L_organ_dataframe.append(organ)
        
        metric_values = []

        for i, recon in enumerate(reconstructor_list):
            for organ in organ_list:
                if recon == 'RM':
                    metric_values.append(float(torch.mean(local_dict_RM['RM_' + metric]['mask_' + organ + '.nii.gz'])))
                else:
                    metric_values.append(float(torch.mean(local_dict_data[i][NET_NAME[i] + '_' + metric]['mask_' + organ + '.nii.gz'])))


        dataframe_local_dict = {'reconstructor' : L_recon_dataframe,
                                'organ' : L_organ_dataframe,
                                'values' : metric_values}

        df = pd.DataFrame(dataframe_local_dict)
        table = df.pivot_table(index='organ',
                            columns='reconstructor',
                            values='values')
        table_list.append(table)

    df1 = table_list[0]
    df2 = table_list[1]

    df1 = df1.add_prefix('VAA_')
    df2 = df2.add_prefix('RC_')

    final_table = pd.concat([df1, df2], axis=1)

    return final_table

print(local_metric_table(DATA_PATH, IMG_PATH, NET_NAME))


import pandas as pd


def dataframe_to_latex(
    df: pd.DataFrame,
    mode: str = "global",
    caption: str = "Table caption",
    label: str = "tab:my_table",
    float_format: str = "%.3f",
) -> str:
    """
    Convert a pandas DataFrame into clean LaTeX table(s) for Overleaf.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to convert.

    mode : str
        Either:
        - "global" : one single table
        - "local"  : automatically split into VAA and RC tables

    caption : str
        Caption of the table.

    label : str
        Label for referencing the table.

    float_format : str
        Float formatting style.

    Returns
    -------
    str
        LaTeX table(s) as a string.
    """

    def clean_name(name):
        """Replace underscores and format names nicely."""
        return str(name).replace("_", " ")

    def make_table(sub_df, caption_text, label_text):

        # Copy to avoid modifying original df
        sub_df = sub_df.copy()

        # Clean columns and index names
        sub_df.columns = [clean_name(col) for col in sub_df.columns]
        sub_df.index = [clean_name(idx) for idx in sub_df.index]

        latex = sub_df.to_latex(
            index=True,
            bold_rows=False,
            float_format=float_format.__mod__,
            escape=False,
            column_format="l" + "c" * len(sub_df.columns),
        )

        return f"""
\\begin{{table}}[ht]
\\centering
\\caption{{{caption_text}}}
\\label{{{label_text}}}
\\renewcommand{{\\arraystretch}}{{1.2}}

{latex}

\\end{{table}}
"""

    # ------------------------------------------------------------------
    # GLOBAL MODE
    # ------------------------------------------------------------------
    if mode == "global":
        return make_table(df, caption, label)

    # ------------------------------------------------------------------
    # LOCAL MODE
    # ------------------------------------------------------------------
    elif mode == "local":

        # Detect columns
        vaa_cols = [col for col in df.columns if "VAA" in col]
        rc_cols = [col for col in df.columns if "RC" in col]

        if len(vaa_cols) == 0 or len(rc_cols) == 0:
            raise ValueError(
                "In local mode, DataFrame columns must contain "
                "'VAA' and 'RC'."
            )

        # Separate tables
        vaa_df = df[vaa_cols].copy()
        rc_df = df[rc_cols].copy()

        # Remove prefixes
        vaa_df.columns = [
            col.replace("VAA ", "").replace("VAA_", "")
            for col in vaa_df.columns
        ]

        rc_df.columns = [
            col.replace("RC ", "").replace("RC_", "")
            for col in rc_df.columns
        ]

        vaa_table = make_table(
            vaa_df,
            caption + " (VAA)",
            label + "_vaa",
        )

        rc_table = make_table(
            rc_df,
            caption + " (RC)",
            label + "_rc",
        )

        return vaa_table + "\n\n" + rc_table

    else:
        raise ValueError("mode must be either 'global' or 'local'")

print(dataframe_to_latex(global_metric_table(DATA_PATH, IMG_PATH, NET_NAME),mode="global", caption="Global Metrics Comparison", label="tab:global_metrics"))
print(dataframe_to_latex(local_metric_table(DATA_PATH, IMG_PATH, NET_NAME), mode="local", caption="Local Metrics Comparison", label="tab:local_metrics"))








