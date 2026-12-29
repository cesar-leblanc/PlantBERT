<a name="readme-top"></a>

<p align="center">
  <a href="https://github.com/cesar-leblanc/plantbert/graphs/contributors"><img src="https://img.shields.io/github/contributors/cesar-leblanc/plantbert" alt="GitHub contributors"></a>
  <a href="https://github.com/cesar-leblanc/plantbert/network/members"><img src="https://img.shields.io/github/forks/cesar-leblanc/plantbert" alt="GitHub forks"></a>
  <a href="https://github.com/cesar-leblanc/plantbert/issues"><img src="https://img.shields.io/github/issues/cesar-leblanc/plantbert" alt="GitHub issues"></a>
  <a href="https://github.com/cesar-leblanc/plantbert/blob/main/UNLICENSE.txt"><img src="https://img.shields.io/github/license/cesar-leblanc/plantbert" alt="License"></a>
  <a href="https://github.com/cesar-leblanc/plantbert/pulls"><img src="https://img.shields.io/github/issues-pr/cesar-leblanc/plantbert" alt="GitHub pull requests"></a>
  <a href="https://github.com/cesar-leblanc/plantbert/stargazers"><img src="https://img.shields.io/github/stars/cesar-leblanc/plantbert" alt="GitHub stars"></a>
  <a href="https://github.com/cesar-leblanc/plantbert/watchers"><img src="https://img.shields.io/github/watchers/cesar-leblanc/plantbert" alt="GitHub watchers"></a>
</p>

<div align="center">
  <a href="https://www.nature.com/articles/s41477-025-02105-7">
    <img src="Images/logo.png" alt="Project logo" width="200">
  </a>
  <h2 align="center">Pl@ntBERT</h2>
  <p align="center">Learning the syntax of plant assemblages</p>
  <a href="https://github.com/cesar-leblanc/plantbert">View framework</a>
  ·
  <a href="https://github.com/cesar-leblanc/plantbert/issues">Report Bug</a>
  ·
  <a href="https://github.com/cesar-leblanc/plantbert/issues">Request Feature</a>
  <h1></h1>
</div>

This is the code for `Pl@ntBERT`, the framework of the paper [Learning the syntax of plant assemblages](https://www.nature.com/articles/s41477-025-02105-7) published in Open Access in *Nature Plants*.  
If you use this code for your work and wish to credit the authors, you can cite the paper:
```
@article{leblanc2025learning,
  title={Learning the syntax of plant assemblages},
  author={Leblanc, C{\'e}sar and Bonnet, Pierre and Servajean, Maximilien and Thuiller, Wilfried and Chytr{\`y}, Milan and A{\'c}i{\'c}, Svetlana and Argagnon, Olivier and Biurrun, Idoia and Bonari, Gianmaria and Bruelheide, Helge and others},
  journal={Nature Plants},
  volume={11},
  number={10},
  pages={2026--2040},
  year={2025},
  publisher={Nature Publishing Group UK London}
}
```
This framework aims to leverage large language models to learn the "syntax" of plant species co-occurrence patterns. In particular, because `Pl@ntBERT` captures latent dependencies between species across diverse ecosystems, the framework can be used to identify the habitats of vegetation plots.

Interested in using `Pl@ntBERT` for your project? I am happy to collaborate with researchers wishing to adapt our tool to their specific ecological contexts (e.g., geographical areas, regional floras, temporal periods, plant taxonomies, habitat systems). If you need assistance with the model or would like to explore its potential for your work, please feel free to contact me at phd.cesar.leblanc@gmail.com!

## 📚 Contents

- [Contents](#-contents)
- [Prerequisites](#-prerequisites)
- [Data](#-data)
- [Installation](#-installation)
- [Examples](#-examples)
  - [Curation](#curation)
  - [Masking](#masking)
  - [Classification](#classification)
  - [Inference](#inference)
  - [Pipeline](#pipeline)
- [Demo](#-demo)
- [Libraries](#-libraries)
- [Roadmap](#-roadmap)
- [Unlicense](#-unlicense)
- [Contributing](#-contributing)
- [Troubleshooting](#-troubleshooting)
- [Team](#-team)
- [Structure](#-structure)
- [Acknowledgements](#-acknowledgements)
- [References](#-references)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## ⏪ Prerequisites

`Pl@ntBERT` has been tested on the following systems:
+ macOS: Sonoma (14.7.1)
+ Linux: CentOS (7.4.1708)
+ Windows: 10 (22H2)

Python 3.8 through 3.11, pip, Git, CUDA, and Git LFS are required.

On many systems Python comes pre-installed. You can try running the following command to check and see if a correct version is already installed:
```script
python --version
```
If Python is not already installed or if it is installed with version 3.7 or lower, you will need to install a functional version of Python on your system by following the [official documentation](https://www.python.org/downloads/) that contains a detailed guide on how to set up Python.

If you have a supported Python version, pip should be included by default. To make sure you have it, you can type:
```script
pip --version
```
If pip is not installed, you can install it by following the instructions [here](https://pip.pypa.io/en/stable/installation/).

To check whether git is already installed or not, you can run:
```script
git --version
```
If git is not installed, please install it by following the official instructions [here](https://git-scm.com/downloads).

To check whether CUDA is already installed or not on your system, you can try running the following command:
```script
nvcc --version
```
If it is not, make sure to follow the instructions [here](https://developer.nvidia.com/cuda-downloads).

To check whether Git LFS is already installed or not on your system, you can try running the following command:
```script
git-lfs --version
```
If Git LFS is not installed, please install it by following the official instructions [here](https://git-lfs.github.com/).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 📊 Data

The framework is optimized for data files from the European Vegetation Archive (EVA). These files contain all the information required for the proper functioning of the framework, i.e., for each vegetation plot the full list of vascular plant species, the estimates of cover abundance of each species, the location and the EUNIS classification. Once the database is downloaded (more information [here](http://euroveg.org/eva-database)), make sure you rename species and header data files respectively as `species.csv` and `header.csv`. All columns from the files are not needed, but if you decide to remove some of them to save space on your computer, make sure that the values are comma-separated and that you have at least:
- the columns `PlotObservationID`, `Species` and `Cover` from the species file (vegetation-plot data)
- the columns `PlotObservationID`, `Habitat`, `Longitude` and `Latitude` from the header file (plot attributes)

You can have other columns, but they will be ignored. Two examples of how your files should look like are present within the `Data` folder (`species_example.csv` and `header_example.csv`).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🔧 Installation

Firstly, `Pl@ntBERT` can be installed via repository cloning almost instantly:
```script
git clone https://github.com/cesar-leblanc/plantbert.git Pl@ntBERT
cd Pl@ntBERT
```

Secondly, make sure that the dependencies listed in the `environment.yml` and `requirements.txt` files are installed.
One way to do so is to use `venv`, which should take a bit less than 3 minutes:
```script
python -m venv ~/environments/pl@ntbert
source ~/environments/pl@ntbert/bin/activate
pip install -r requirements.txt
```

Thirdly, make sure you installed the pre-trained and fine-tuned models (as they have a large size, this is the longest step, which could take a bit more than three quarters):
```script
git lfs install
git clone https://huggingface.co/CesarLeblanc/bert-base-uncased Models/bert-base-uncased
git clone https://huggingface.co/CesarLeblanc/bert-large-uncased Models/bert-large-uncased
git clone https://huggingface.co/CesarLeblanc/plantbert_fill_mask_model Models/plantbert_fill_mask_model
git clone https://huggingface.co/CesarLeblanc/plantbert_text_classification_model Models/plantbert_text_classification_model
```

Starting from this point, all commands have to be launched within the `Scripts` folder:
```script
cd Scripts
```

Then, to check that the installation went well, use the following command:
```script
python main.py --pipeline check
```

If the framework was properly installed, it should output after a few seconds:
```script
Files are all present.

Dependencies are correctly installed.

Environment is properly configured.
```

All in all, the whole installation is expected to take a maximum of one hour on any "normal" computer.

Make sure to place your species and header data files inside the `Data` folder before going further.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🎒 Examples

### Curation

To pre-process the data from the EVA and create the fill-mask and text classification datasets:
```script
python main.py --pipeline curation
```

Some changes can be made from this command to create another dataset. Here is an example to create a dataset with 5 different splits with blocks of 30 arc-minutes and while considering that species and habitat types appearing less than 5 times are rare:
```script
python main.py --pipeline curation --k_folds 5 --spacing 0.5 --occurrences 5
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Masking

To train and evaluate a masked language model on the datasets previously obtained using cross validation, run the following command:
```script
python main.py --pipeline masking
```

Some changes can be made from this command to evaluate other parameters. Here is an example to train the model with a batch size of 4 and a learning rate of 1e-5 during 10 epochs:
```script
python main.py --pipeline masking --batch_size 4 --learning_rate 1e-5 --epochs 10
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Classification

To train a habitat type classifier from the labeled dataset previously obtained and save its weights, run the following command:
```script
python main.py --pipeline classification
```

Some changes can be made from this command to train another classifier. Here is an example to train a large model on a pair of (train, validation) sets while sorting the species in a random order:
```script
python main.py --pipeline classification --model large --method random --folds 2
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Inference

Before making predictions, make sure you include a new file that describes the vegetation data of your choice in the `Datasets` folder: `vegetation_plots.csv`. The file, tab-separated, should contain only one column (if there are other columns they will be ignored):
- `Observations` (strings): a list of comma-separated names of species, ranked (if possible) in order of abundance

An example of how your file should look like is present within the `Datasets` folder (`vegetation_plots_example.csv`). After the inference, your file will be overwritten with a new `Habitat` column (if habitat prediction is enabled) and/or new `Likely missing species`, `Scores of likely missing species`, `Positions of likely missing species`, and `Completed vegetation plots` columns (if species prediction is enabled).

To predict the missing species and habitat classes of the new samples using previously trained models, make sure the weights of the desired models are stored in the `Models` folder. You can also use the models already provided (i.e., first fold of a base model trained on dominance-ordered species sequences with a batch size of 2 and a learning rate of 2e-5 that encodes binomial names as one token) and then run the following command:
```script
python main.py --pipeline inference
```

Some changes can be made from this command to predict differently. Here is an example to predict the 3 most likely habitat types using the first fold of an already trained base model with a batch size of 2 and a learning rate of 1e-05 on randomly-ordered species sequences:
```script
python main.py --pipeline inference --model_habitat plantbert_text_classification_model_base_random_2_1e-05_0 --predict_species False --k_habitat 3
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Pipeline

To run the full pipeline and perform all tasks at once (i.e., checking if the framework is correctly installed, pre-processing data to create curated datasets, training and evaluating a masked language model, using it to fine-tune a habitat type classifier, and predicting missing species and habitat types of vegetation plots), run the following command:
```script
python main.py --pipeline check curation masking classification inference
```

<div align="center">
  <img src="Images/tasks.png" alt="Project tasks" width="1000">
</div>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 👀 Demo

If you only have a few vegetation plots from which you want to find potentially missing species or identify the habitat type, a quicker and easier way to use `Pl@ntBERT` is to visit the application hosted [here](https://huggingface.co/spaces/CesarLeblanc/plantbert_space).
  
<p align="center">
  <a href="https://huggingface.co/spaces/CesarLeblanc/plantbert_space">
    <img height="250" src="Images/identification.png" alt="Demo of identification" />
  </a>
  <img width="30" />
  <a href="https://huggingface.co/spaces/CesarLeblanc/plantbert_space">
    <img height="250" src="Images/retrieval.png" alt="Demo of retrieval" />
  </a>
</p>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🧠 Libraries

This section lists every major framework/library used to create the models included in the project:

* [![PyTorch](https://img.shields.io/badge/PyTorch-red?logo=pytorch&logoColor=white)](https://pytorch.org/) - for tensor computation with strong GPU acceleration
* [![scikit-learn](https://img.shields.io/badge/scikit--learn-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org) - for quantifying the quality of the predictions
* [![Hugging Face](https://img.shields.io/badge/Hugging_Face-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/) - for pretrained models to perform training tasks
* [![pandas](https://img.shields.io/badge/pandas-blue?logo=pandas&logoColor=white)](https://pandas.pydata.org/) - for fast, flexible, and expressive data structures
* [![Verde](https://img.shields.io/badge/verde-green?logo=github&logoColor=white)](https://github.com/fatiando/verde) - for processing spatial data and interpolating it
<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🚆 Roadmap

This roadmap outlines the planned features and milestones for the project. Please note that the roadmap is subject to change and may be updated as the project progresses.

- [ ] Implement multilingual user support
    - [x] English
    - [ ] French
- [ ] Integrate new popular LLMs
    - [x] BERT
    - [ ] RoBERTa
    - [ ] DistilBERT
    - [ ] ALBERT
    - [ ] BioBERT
- [ ] Add more habitat typologies
    - [x] EUNIS
    - [ ] NPMS
- [ ] Include other data aggregators
    - [x] EVA
    - [ ] TAVA
- [ ] Offer several powerful frameworks
    - [x] PyTorch
    - [ ] TensorFlow
    - [ ] JAX
- [ ] Allow data parallel training
    - [x] Multithreading
    - [ ] Multiprocessing
- [ ] Supply different classification strategies
    - [x] Top-k classification
    - [ ] Average-k classification

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🤲 Unlicense

This framework is distributed under the Unlicense, meaning that it is dedicated to public domain. See `UNLICENSE.txt` for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 👫 Contributing

If you plan to contribute new features, please first open an issue and discuss the feature with us. See `CONTRIBUTING.md` for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🚥 Troubleshooting

- an internet connection is necessary for the check task (for GitHub access) and for the curation and inference tasks (for GBIF normalization).
- before using a model for inference, make sure you trained this exact same model (with the required set of parameters) on the given task.
- before curating a dataset, make sure it contains enough vegetation data (the more the better, for the number of vegetation plots, plant observations, and unique species).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🏢 Team

`Pl@ntBERT` is a community-driven project with several skillful engineers and researchers contributing to it.  
`Pl@ntBERT` is currently maintained by [César Leblanc](https://github.com/cesar-leblanc) with major contributions coming from [Alexis Joly](https://github.com/alexisjoly), [Pierre Bonnet](https://github.com/bonnetamap), [Maximilien Servajean](https://github.com/maximiliense), and the amazing people from the [Pl@ntNet Team](https://github.com/plantnet) in various forms and means.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🚧 Structure

    .
    ├── .github                                   -> Files for GitHub
    │   ├── ISSUE_TEMPLATE                        -> Templates for issues
    │   │   ├── bug_report.md                     -> Bug report template
    │   │   └── feature_request.md                -> Feature request template
    │   └── pull_request_template.md              -> Pull request template
    ├── CODE_OF_CONDUCT.md                        -> Community guidelines
    ├── CONTRIBUTING.md                           -> Instructions for contribution
    ├── Data                                      -> Data files
    │   ├── eunis_habitats.xlsx                   -> EUNIS habitat data
    │   ├── header_example.csv                    -> Header example file
    │   └── species_example.csv                   -> Species example data
    ├── Datasets                                  -> Datasets for vegetation
    │   └── vegetation_plots_example.csv          -> Vegetation plots example data
    ├── Images                                    -> Image assets
    │   ├── commission.png                        -> Logo of Commission
    │   ├── guarden.png                           -> Logo of GUARDEN
    │   ├── identification.png                    -> Illustration of classification
    │   ├── logo.png                              -> Logo of Pl@ntBERT
    │   ├── mambo.png                             -> Logo of MAMBO
    │   ├── retrieval.png                         -> Illustration of masking
    │   └── tasks.png                             -> List of tasks image
    ├── Models                                    -> Pre-trained and fine-tuned models
    ├── README.md                                 -> Project overview
    ├── SECURITY.md                               -> Security policy
    ├── Scripts                                   -> Code scripts for the project
    │   ├── __init__.py                           -> Package initialization
    │   ├── cli.py                                -> Command-line interface
    │   ├── data                                  -> Data-related scripts
    │   │   ├── __init__.py                       -> Package initialization
    │   │   ├── load_data.py                      -> Load data scripts
    │   │   ├── preprocess_data.py                -> Preprocess data scripts
    │   │   ├── save_data.py                      -> Save data scripts
    │   │   └── utils_data.py                     -> Data utilities
    │   ├── epoch                                 -> Training and testing scripts
    │   │   ├── __init__.py                       -> Package initialization
    │   │   ├── test_epoch.py                     -> Test models per epoch
    │   │   ├── train_epoch.py                    -> Train models per epoch
    │   │   └── utils_epoch.py                    -> Epoch-related utilities
    │   ├── main.py                               -> Main entry point
    │   ├── metrics                               -> Metric computation
    │   │   ├── __init__.py                       -> Package initialization
    │   │   ├── accuracy.py                       -> Accuracy calculation
    │   │   ├── f1.py                             -> F1-score calculation
    │   │   ├── precision.py                      -> Precision calculation
    │   │   └── recall.py                         -> Recall calculation
    │   ├── modeling                              -> Model-related scripts
    │   │   ├── __init__.py                       -> Package initialization
    │   │   ├── load_modeling.py                  -> Load model scripts
    │   │   ├── preprocess_modeling.py            -> Preprocess input for models
    │   │   ├── save_modeling.py                  -> Save trained models
    │   │   └── utils_modeling.py                 -> Model utilities
    │   ├── pipelines                             -> Task-specific pipelines
    │   │   ├── __init__.py                       -> Package initialization
    │   │   ├── check.py                          -> Debug pipelines
    │   │   ├── classification.py                 -> Text classification pipeline
    │   │   ├── curation.py                       -> Dataset curation pipeline
    │   │   ├── inference.py                      -> Inference pipeline
    │   │   └── masking.py                        -> Fill-mask pipeline
    │   ├── submission_script.sh                  -> Job submission script
    │   └── utils.py                              -> General utilities
    ├── UNLICENSE.txt                             -> Public domain license
    ├── environment.yml                           -> Conda environment file
    └── requirements.txt                          -> Python dependencies

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🙏 Acknowledgements

The research leading to the creation of `Pl@ntBERT` was funded by the European Commission through the `GUARDEN` (safeGUARDing biodivErsity aNd critical ecosystem services across sectors and scales) and `MAMBO` (Modern Approaches to the Monitoring of BiOdiversity) projects. These projects received funding from the European Union's Horizon Europe research and innovation programme under grant agreements number 101060693 (start date of 1 November 2022 and end date of 31 October 2025) and number 101060639 (start date of 1 September 2022 and end date of 31 August 2026), respectively.

<p align="center">
  <a href="https://guarden.org/">
    <img height="75" src="Images/guarden.png" alt="Logo of GUARDEN" />
  </a>
  <img width="150" />
  <a href="https://www.mambo-project.eu/">
    <img height="75" src="Images/mambo.png" alt="Logo of MAMBO" />
  </a>
</p>

The content of this repository reflects the views of its authors only, and the European Commission cannot be held responsible for any use that may be made of the code contained herein.

<div align="center">
  <a href="https://commission.europa.eu/index_en">
    <img height="150" src="Images/commission.png" alt="Logo of Commission">
  </a>
</div>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🎓 References

Here is an unexhaustive list of academic research works leveraging `Pl@ntBERT`:
- **Leblanc, C.**, et al. (2024). Pl@ntBERT: leveraging large language models to enhance vegetation classification through species composition analysis. In *European Congress of Conservation Biology*. ([Pl@ntBERT used to encode vegetation patterns and enhance their classifications](https://hal.science/hal-05182730v1/document))
- **Leblanc, C.**, et al. (2025). Learning the syntax of plant assemblages. In *Nature Plants*. ([Pl@ntBERT used to predict habitat types and missing plant species](https://doi.org/10.1038/s41477-025-02105-7))
- **Leblanc, C.**, et al. (2025). Mapping biodiversity at very-high resolution in Europe. In *Computer Vision and Pattern Recognition*. ([Pl@ntBERT used to map the distribution of habitats in Europe](https://doi.org/10.1109/CVPRW67362.2025.00221))
- **Picek, L.**, et al. (2025). GeoPl@ntNet: A Platform for Exploring Essential Biodiversity Variables. In *European Conference on Artificial Intelligence*. ([Pl@ntBERT used in a platform for exploring habitats distribution predictions](https://doi.org/10.3233/FAIA251430))
- **Palard, R.**, et al. (2025). GeoPl@ntNet: A High-Resolution Biodiversity Mapping Platform for Environmental Forensics. In *Biodiversity Information Science and Standards*. ([Pl@ntBERT used to predict standardized habitat types for environmental forensics](https://doi.org/10.3897/biss.9.181374))
- **Henriet, C.**, et al. (2026). Refining the pollen signal of mountain peatlands: A phytosociology-based calibration in the Massif central (France). In *Review of Palaeobotany and Palynology*. ([Pl@ntBERT used to classify surveys into habitats without using abundance](https://doi.org/10.1016/j.revpalbo.2026.105687))
- **Živatkauskienė, V.**, et al. (2026). Comparing Vegetation Characteristics and Production Outcomes of Semi-Natural Permanent Grassland and Sown Ley: A Case Study in a Hemi-Boreal Region. In *Plants*. ([Pl@ntBERT used to identify the most likely habitat of microplots](https://doi.org/10.3390/plants15193026))
- **Soto, G.**, et al. (2026). Does Tropical Adaptation Help Plant Language Models Generalize? A Split-Sensitivity Evaluation. In *Empirical Methods in Natural Language Processing*. ([Pl@ntBERT used to predict climatic variables from tropical plant assemblages](https://doi.org/10.18653/2026.climatenlp-1.6))

<p align="right">(<a href="#readme-top">back to top</a>)</p>