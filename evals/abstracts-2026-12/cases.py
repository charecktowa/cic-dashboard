"""45 CIC research topic queries for the OpenAlex abstracts A/B evaluation.

Each case has:
- id: stable identifier
- group: 'cases_toml' (adapted from tests/eval/cases.toml, never heldout.toml),
         'domain' (broader CIC areas), or 'method_specific' (queries targeting specific
         methods/datasets/tasks often absent from short titles)
- query: natural Spanish/English search string as entered in «Encuentra tu lab»
- pattern: case-insensitive regex over accent-stripped text to build transparent
           silver-standard relevance sets (known_by_title, known_only_in_abstract,
           thesis_project_only)
- must_find: optional verified names (from tests/eval/cases.toml)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TopicCase:
    id: str
    group: str
    query: str
    pattern: str
    must_find: tuple[str, ...] = ()


CASES: tuple[TopicCase, ...] = (
    # --- Adapted from tests/eval/cases.toml (never heldout.toml) ---
    TopicCase(
        "medical-images-seg",
        "cases_toml",
        "segmentación de imágenes médicas",
        r"\b(segmenta\w*.*\b(medic\w*|tumor|brain|cerebr\w*|retina\w*|mri|ct\b|radiograph|x-ray|lesion|organ|lung|pulmon|mammogram|ultrasound|cell\w*)|(medic\w*|tumor|brain|cerebr\w*|retina\w*|mri|mammogram|lesion|ultrasound)\b.*segmenta\w*)",
    ),
    TopicCase(
        "blockchain",
        "cases_toml",
        "blockchain y contratos inteligentes",
        r"\b(blockchain|cadena de bloques|smart contract|ethereum|hyperledger)\b",
    ),
    TopicCase(
        "quantum-computing",
        "cases_toml",
        "cómputo cuántico y algoritmos cuánticos",
        r"\b(quantum|cuantic\w*|qubit)\b",
    ),
    TopicCase(
        "cv-agriculture",
        "cases_toml",
        "computer vision for agriculture and plant diseases",
        r"\b(agricult\w*|crop\w*|cultivo\w*|plant disease|leaf disease|weed|plaga|maize|maiz|tomato|jitomate|coffee.*leaf|precision agriculture)\b",
    ),
    TopicCase(
        "eeg-biomedical",
        "cases_toml",
        "filtrado y procesamiento de señales biomédicas EEG",
        r"\b(eeg|electroencefalogra\w*|electroencephalogra\w*|bci\b|brain.computer|ecg\b|electrocardiogra\w*|emg\b|electromiogra\w*)\b",
    ),
    TopicCase(
        "nahuatl-indigenous",
        "cases_toml",
        "procesamiento de lenguaje natural para náhuatl y lenguas indígenas",
        r"\b(nahuatl|indigen\w*|zapotec\w*|mixtec\w*|maya\b|otomi|low.resource language|lenguas originarias|mexican indigenous)\b",
        must_find=("Grigori Sidorov", "Alexander Gelbukh", "Olga Kolesnikova"),
    ),
    TopicCase(
        "deaf-sign-language",
        "cases_toml",
        "traducción de lengua de señas y apoyo a personas sordas",
        r"\b(sign language|lengua de senas|lenguaje de senas|sord\w*|deaf|lsm\b)\b",
        must_find=("Sergio Sandoval Reyes",),
    ),
    TopicCase(
        "robotic-arms",
        "cases_toml",
        "control de brazos robóticos y manipuladores",
        r"\b(robotic arm|brazo\w* robot\w*|manipulator|manipulador\w*|exoskeleton|exoesqueleto)\b",
    ),
    TopicCase(
        "misogyny-hate-speech",
        "cases_toml",
        "detección de misoginia y discurso de odio en redes sociales",
        r"\b(misogyn\w*|misogini\w*|hate speech|discurso de odio|sexis\w*|abusive|agresiv\w*.*twitter|cyberbullying|violencia.*mujer)\b",
    ),
    TopicCase(
        "visual-disability",
        "cases_toml",
        "tecnologías de asistencia para personas con discapacidad visual",
        r"\b(blind|cieg\w*|discapacidad visual|visually impaired|braille|baja vision|low vision)\b",
    ),
    TopicCase(
        "data-video-compression",
        "cases_toml",
        "compresión de datos, imágenes o video",
        r"\b(compres\w*.*(video|imagen|image|datos|data|audio|hevc|h\.264|h\.265|jpeg|wavelet)|(video|image|imagen|data|datos)\b.*compres\w*)\b",
    ),
    TopicCase(
        "alzheimer-elderly",
        "cases_toml",
        "detección de Alzheimer y apoyo a adultos mayores",
        r"\b(alzheimer|demencia|dementia|parkinson|adultos mayores|elderly|envejecimiento)\b",
    ),
    TopicCase(
        "earthquakes-seismic",
        "cases_toml",
        "análisis y detección de sismos y señales sísmicas",
        r"\b(earthquake|sismo\w*|sismic\w*|seismic|terremoto\w*|seismogram)\b",
    ),
    TopicCase(
        "finance-ml",
        "cases_toml",
        "finanzas, bolsa de valores y aprendizaje automático",
        r"\b(financ\w*|stock market|bolsa de valores|criptomoned\w*|cryptocurrenc\w*|bitcoin|trading|credit risk|riesgo crediticio|portfolio|forex)\b",
    ),
    TopicCase(
        "music-computing",
        "cases_toml",
        "música por computadora y análisis de audio musical",
        r"\b(music\w*|musical|acorde\w*|chord|melody|melodia|instrumento\w* musical|audio classification)\b",
    ),
    TopicCase(
        "sports-games",
        "cases_toml",
        "inteligencia artificial aplicada a deportes, fútbol o videojuegos",
        r"\b(soccer|futbol|sport\w*|deporte\w*|videojuego\w*|video game|chess|ajedrez)\b",
    ),
    # --- Broader CIC research areas ---
    TopicCase(
        "cybersecurity-ids",
        "domain",
        "ciberseguridad, detección de intrusos, malware y botnets en IoT",
        r"\b(intrusion detection|deteccion de intrusos|malware|ransomware|phishing|botnet|ddos|cybersecurity|ciberseguridad|iot.*security|seguridad.*iot)\b",
    ),
    TopicCase(
        "fpga-hardware",
        "domain",
        "arquitectura de computadoras, FPGA y sistemas embebidos",
        r"\b(fpga|vhdl|verilog|asic\b|hardware accelerator|acelerador en hardware|embedded system|sistema embebido)\b",
    ),
    TopicCase(
        "drones-uav",
        "domain",
        "navegación autónoma y control de drones y vehículos aéreos no tripulados",
        r"\b(uav\b|drone\w*|dron\b|quadrotor|cuadrirotor|unmanned aerial|vehiculo aereo no tripulado)\b",
    ),
    TopicCase(
        "sentiment-emotion",
        "domain",
        "análisis de sentimientos, detección de emociones y sarcasmo en texto",
        r"\b(sentiment analysis|analisis de sentimientos|opinion mining|emotion recognition|deteccion de emociones|sarcasm|irony|ironia)\b",
    ),
    TopicCase(
        "transformers-llm",
        "domain",
        "modelos de lenguaje grandes, BERT y arquitecturas transformer",
        r"\b(bert\b|roberta|gpt|llm\b|large language model|modelos de lenguaje|transformer\w*)\b",
    ),
    TopicCase(
        "generative-gans",
        "domain",
        "modelos generativos, redes adversarias GAN y autoencoders",
        r"\b(generative adversarial|\bgans?\b|diffusion model|autoencoder|variational autoencoder)\b",
    ),
    TopicCase(
        "graph-neural-networks",
        "domain",
        "redes neuronales en grafos GNN y análisis de redes complejas",
        r"\b(graph neural|\bgnn\b|complex network|redes complejas|social network analysis|community detection|deteccion de comunidades)\b",
    ),
    TopicCase(
        "evolutionary-metaheuristics",
        "domain",
        "algoritmos genéticos, cómputo evolutivo y metaheurísticas multiobjetivo",
        r"\b(genetic algorithm|algoritmo\w* genetico|particle swarm|ant colony|differential evolution|evolutionary algorithm|metaheuristic\w*|multi.objective)\b",
    ),
    TopicCase(
        "fuzzy-control",
        "domain",
        "lógica difusa, control difuso y sistemas neuro-difusos",
        r"\b(fuzzy logic|logica difusa|fuzzy control|control difuso|neuro.fuzzy|anfis|type.2 fuzzy)\b",
    ),
    TopicCase(
        "covid-epidemiology",
        "domain",
        "modelado epidemiológico y análisis de datos de COVID-19",
        r"\b(covid|sars.cov|coronavirus|pandemia|pandemic|epidemiolog\w*)\b",
    ),
    TopicCase(
        "remote-sensing-gis",
        "domain",
        "percepción remota, imágenes satelitales, SIG e incendios forestales",
        r"\b(satellite|satelital|landsat|sentinel|remote sensing|percepcion remota|gis\b|sig\b|geoespacial|geospatial|deforestation|incendio\w* forestal|wildfire)\b",
    ),
    TopicCase(
        "depression-mental-health",
        "domain",
        "detección de depresión, ansiedad y salud mental con inteligencia artificial",
        r"\b(depression|depresion|suicide|suicidio|mental health|salud mental|anxiety|ansiedad|autism|autismo)\b",
    ),
    TopicCase(
        "urban-mobility-traffic",
        "domain",
        "tráfico vehicular, movilidad urbana y ciudades inteligentes",
        r"\b(traffic|trafico|movilidad|mobility|smart cit\w*|ciudad inteligente|transporte publico|ecobici|urban mobility)\b",
    ),
    TopicCase(
        "biometrics-fingerprint",
        "domain",
        "biometría, reconocimiento facial y huellas dactilares",
        r"\b(fingerprint|huella\w* dactilar|face recognition|reconocimiento facial|biometric\w*|iris recognition|gait recognition)\b",
    ),
    TopicCase(
        "spiking-associative",
        "domain",
        "redes neuronales pulsantes, cómputo neuromórfico y memorias asociativas",
        r"\b(spiking neural|snn\b|neuromorphic|neuromorf\w*|hebbian|associative memory|memoria asociativa|morphological neural)\b",
    ),
    TopicCase(
        "recommender-systems",
        "domain",
        "sistemas de recomendación y filtrado colaborativo",
        r"\b(recommender system|sistema\w* de recomendacion|collaborative filtering|filtrado colaborativo)\b",
    ),
    TopicCase(
        "fake-news-misinfo",
        "domain",
        "detección de noticias falsas, desinformación y verificación de hechos",
        r"\b(fake news|noticias falsas|misinformation|desinformacion|fact.check|rumor detection|propaganda)\b",
    ),
    TopicCase(
        "privacy-cryptography",
        "domain",
        "criptografía, privacidad diferencial, esteganografía y aprendizaje federado",
        r"\b(federated learning|aprendizaje federado|differential privacy|privacidad diferencial|homomorphic|criptografia|cryptograph\w*|steganograph\w*|esteganografia|watermarking)\b",
    ),
    TopicCase(
        "time-series-forecast",
        "domain",
        "pronóstico de series de tiempo con redes recurrentes LSTM",
        r"\b(time series|series de tiempo|forecasting|pronostico|lstm\b|arima\b)\b",
    ),
    TopicCase(
        "reinforcement-learning",
        "domain",
        "aprendizaje por refuerzo y toma de decisiones secuenciales",
        r"\b(reinforcement learning|aprendizaje por refuerzo|q.learning|markov decision|deep rl)\b",
    ),
    TopicCase(
        "explainable-ai",
        "domain",
        "inteligencia artificial explicable e interpretabilidad de modelos",
        r"\b(explainable|explicab\w*|interpretabil\w*|\bxai\b|shap\b|lime\b|grad.cam)\b",
    ),
    TopicCase(
        "plagiarism-authorship",
        "domain",
        "detección de plagio, estilometría y atribución de autoría",
        r"\b(plagiarism|plagio|authorship attribution|atribucion de autoria|author profiling|stylometr\w*)\b",
    ),
    TopicCase(
        "cancer-oncology",
        "domain",
        "detección y clasificación de cáncer en mastografías o imágenes clínicas",
        r"\b(cancer|carcinoma|melanoma|leukemia|leucemia|mammogra\w*|mastografia|breast cancer|lung cancer)\b",
    ),
    TopicCase(
        "diabetes-cardiovascular",
        "domain",
        "diagnóstico de diabetes, arritmias cardíacas y retinopatía diabética",
        r"\b(diabetes|diabetic|diabet\w*|hypertension|hipertension|cardiovascular|heart disease|arrhythmia|arritmia|glaucoma|retinopath\w*)\b",
    ),
    # --- Method / dataset-specific queries (details often only in abstracts) ---
    TopicCase(
        "yolo-object-detection",
        "method_specific",
        "detección de objetos en tiempo real con YOLO",
        r"\b(yolo\w*|you only look once)\b",
    ),
    TopicCase(
        "unet-medical-segmentation",
        "method_specific",
        "arquitectura U-Net para segmentación semántica de imágenes",
        r"\b(u.net|unet)\b",
    ),
    TopicCase(
        "transfer-learning-cnn",
        "method_specific",
        "transfer learning con redes preentrenadas como ResNet o VGG",
        r"\b(transfer learning|aprendizaje por transferencia|resnet|vgg16|vgg19|mobilenet|efficientnet|inceptionv3)\b",
    ),
    TopicCase(
        "imbalanced-smote",
        "method_specific",
        "clasificación con clases desbalanceadas y sobremuestreo SMOTE",
        r"\b(imbalanced|desbalancead\w*|smote|oversampling|undersampling|class imbalance)\b",
    ),
    TopicCase(
        "hawc-gamma-astrophysics",
        "method_specific",
        "análisis de datos de rayos gamma y astrofísica con el observatorio HAWC",
        r"\b(hawc|gamma.ray|rayos gamma|cosmic ray|rayos cosmicos|pierre auger)\b",
    ),
)
