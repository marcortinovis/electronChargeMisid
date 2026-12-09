MONTECARLO = {
    '2022'      : {
        'mcProduction'  : 'Summer22_130x_nAODv12_Full2022v12__old',
        'mcSteps'       : 'MCl2loose2022v12__MCCorr2022v12JetScaling__l2tight',
        'files'         : 'DYto2L-2Jets_MLL-50',
    },
    '2022EE'    : {
        'mcProduction'  : 'Summer22EE_130x_nAODv12_Full2022v12__old',
        'mcSteps'       : 'MCl2loose2022EEv12__MCCorr2022EEv12JetScaling__l2tight',
        'files'         : 'DYto2L-2Jets_MLL-50',
    },
    '2023'      : {
        'mcProduction'  : 'Summer23_130x_nAODv12_Full2023v12__old',
        'mcSteps'       : 'MCl2loose2023v12__MCCorr2023v12JetScaling__l2tight',
        'files'         : 'DYto2L-2Jets_MLL-50',
    },
    '2023BPix'  : {
        'mcProduction'  : 'Summer23BPix_130x_nAODv12_Full2023BPixv12__old',
        'mcSteps'       : 'MCl2loose2023BPixv12__MCCorr2023BPixv12JetScaling__l2tight',
        'files'         : 'DYto2L-2Jets_MLL-50',
    },
    '2024'      : {
        'mcProduction'  : 'Summer24_150x_nAODv15_Full2024v15__old',
        'mcSteps'       : 'MCl2loose2024v15__MCCorr2024v15__JERFrom23BPix__l2tight',
        'files'         : 'DYto2E-2Jets_MLL-50',
    },
}


DATA = {
    '2022'      : {
        'dataReco': 'Run2022_ReReco_nAODv12_Full2022v12__old',
        'dataSteps': 'DATAl2loose2022v12__l2loose',
        'DataRun': [['C', 'Run2022C-ReReco-v1'], ['D', 'Run2022D-ReReco-v1']],
        'DataSets': ['EGamma'], 
    },
    '2022EE'    : {
        'dataReco': 'Run2022EE_Prompt_nAODv12_Full2022v12__old',
        'dataSteps': 'DATAl2loose2022EEv12__l2loose',
        'DataRun': [['E', 'Run2022E-Prompt-v1'], ['F', 'Run2022F-Prompt-v1'], ['G', 'Run2022G-Prompt-v1']],
        'DataSets': ['EGamma'],
    },
    '2023'      : {
        'dataReco': 'Run2023_Prompt_nAODv12_Full2023v12__old',
        'dataSteps': 'DATAl2loose2023v12__l2loose',
        'DataRun': [['Cv1', 'Run2023C-Prompt-v1'], ['Cv2', 'Run2023C-Prompt-v2'], ['Cv3', 'Run2023C-Prompt-v3'], ['Cv4', 'Run2023C-Prompt-v4']],
        'DataSets': ['EGamma0', 'EGamma1'],
    },
    '2023BPix'  : {
        'dataReco': 'Run2023BPix_Prompt_nAODv12_Full2023BPixv12__old',
        'dataSteps': 'DATAl2loose2023BPixv12__l2loose',
        'DataRun': [['Dv1', 'Run2023D-Prompt-v1'], ['Dv2', 'Run2023D-Prompt-v2']],
        'DataSets': ['EGamma0', 'EGamma1'],
    },
    '2024'      : {
        'dataReco': 'Run2024_ReRecoCDE_PromptFGHI_nAODv15_Full2024v15_EGamma__old', # specific for EGamma
        'dataSteps': 'DATAl2loose2024v15__l2loose',
        'DataRun': [['C', 'Run2024C-ReReco-v1'], ['D', 'Run2024D-ReReco-v1'], ['E', 'Run2024E-ReReco-v1'], ['F', 'Run2024F-Prompt-v1'], ['G', 'Run2024G-Prompt-v1'], ['H', 'Run2024H-Prompt-v1'], ['Iv1', 'Run2024I-Prompt-v1'], ['Iv2', 'Run2024I-Prompt-v2']],
        'DataSets': ['EGamma0', 'EGamma1'],
    },
    '2025'      : {
        'dataReco': 'Run2025_PromptCDEFG_nAODv15_Full2025v15_EGamma__old', # specific for EGamma
        'dataSteps': 'DATAl2loose2025v15__l2loose',
        'DataRun': [['C', 'Run2025C-Prompt-v1'], ['C', 'Run2025C-Prompt-v2'], ['D', 'Run2025D-Prompt-v1'], ['E', 'Run2025E-Prompt-v1'], ['F', 'Run2025F-Prompt-v1'], ['F', 'Run2025F-Prompt-v2'], ['G', 'Run2025G-Prompt-v1']],
        'DataSets': ['EGamma0', 'EGamma1', 'EGamma2', 'EGamma3'],
    },
    '2026'      : {
        'dataReco': 'Run2026_PromptBD_nAODv15_Full2026v15_EGamma__old', # specific for EGamma
        'dataSteps': 'DATAl2loose2026v15__l2loose',
        'DataRun': [['B', 'Run2026B-Prompt-v1'], ['D', 'Run2026D-Prompt-v1']],
        'DataSets': ['EGamma0', 'EGamma1', 'EGamma2', 'EGamma3', 'EGamma4', 'EGamma5'],
    },
}
