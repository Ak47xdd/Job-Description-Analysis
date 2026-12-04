"""
sym_map.py - All synonyms for the TF-IDF Vectorizer
"""

TAXONOMY_VERSION = "v15-java-api-cloud-ci-github-taxonomy"

SYNONYM_MAP = {
    # docker 
    'containeriz':              'docker',
    'containerize':             'docker',

    # git 
    'version control':          'git',
    'source control':           'git',

    # github 
    'gitlab':                   'github',
    'bitbucket':                'github',
    'pull request':             'github',

    # ci/cd 
    'infrastructure-as-code':   'platform engineering',
    'continuous integration':   'ci/cd',
    'continuous deployment':    'ci/cd',
    'continuous delivery':      'ci/cd',
    'github actions':           'ci/cd',
    'gitlab ci':                'ci/cd',
    'jenkins':                  'ci/cd',
    'devops':                   'ci/cd',
    'cicd':                     'ci/cd',

    # genai
    'generative ai':            'genai',
    'frontier model':           'genai',
    'foundation model':         'genai',
    'gen ai':                   'genai',
    'gemini':                   'genai',
    'claude':                   'genai',
    'gpt':                      'genai',
    'large language models':    'llms',
    'large language model':     'llms',
    'llm':                       'llms',
    'ai tools':                 'ai/ml',

    # Consolidated parent buckets: normalize framework variants to one label.
    '.net core':                '.net',
    'asp.net core':              '.net',
    'asp.net':                   '.net',
    'asp.net mvc':               '.net',
    'asp.net web api':            '.net',
    '.net framework':            '.net',
    'dotnet core':               '.net',
    'artificial intelligence':  'ai/ml',
    'machine learning':         'ai/ml',
    'machine-learning':         'ai/ml',
    'ai/ml':                    'ai/ml',
    'ml':                       'ai/ml',

    # backend / full-stack taxonomy
    'backend services':         'backend',
    'backend engineering':      'backend',
    'full stack':                'full-stack',

    # agents
    'multi-agent':              'agents',
    'orchestrat':               'agents',
    'agentic':                  'agents',
    'copilot':                  'agents',

    # mcp
    'model context protocol':   'mcp',
    'protocol wrapper':         'mcp',
    'function calling':         'mcp',
    'tool call':                'mcp',

    # prompt engineering 
    'prompt engineer':          'prompt engineering',
    'chain-of-thought':         'prompt engineering',
    'system prompt':            'prompt engineering',
    'few-shot':                 'prompt engineering',
    'zero-shot':                'prompt engineering',
    'prompt design':            'prompt engineering',

    # mlops 
    'experiment track':         'mlops',
    'model monitor':            'mlops',
    'model deploy':             'mlops',
    'model registry':           'mlops',
    'ml ops':                   'mlops',

    # kubernetes   
    'k8s':                      'kubernetes',
    'helm':                     'kubernetes',
    'eks':                      'kubernetes',
    'aks':                      'kubernetes',
    'gke':                      'kubernetes',

    # sql 
    'postgresql':               'sql',
    'postgres':                 'sql',
    'pgvector':                 'sql',
    'snowflake':                'sql',
    'databricks':               'sql',
    'mysql':                    'sql',
    'nosql':                    'sql',

    # vectordb 
    'vector search':            'vectordb',
    'vector db':                'vectordb',
    'vector dbs':               'vectordb',
    'azure ai search':          'vectordb',
    'vector database':          'vectordb',
    'vector store':             'vectordb',
    'embedding store':          'vectordb',
    'pinecone':                 'vectordb',
    'chromadb':                 'vectordb',
    'weaviate':                 'vectordb',
    'qdrant':                   'vectordb',
    'faiss':                    'vectordb',
    'milvus':                   'vectordb',

    # nlp
    # Keep the full phrase intact for both SBERT semantic context and
    # deterministic lexical recovery. The previous map only handled
    # "natural language", so an explicit "Natural Language Processing (NLP)"
    # requirement could remain invisible to the output label.
    'natural language processing': 'nlp',
    'natural-language processing': 'nlp',
    'natural language':         'nlp',
    'nlp':                      'nlp',
    'named entity':             'nlp',
    'text classification':      'nlp',

    # aws/azure -- cloud-provider aliases share one canonical bucket
    'microsoft azure':          'aws/azure',
    'amazon web services':      'aws/azure',
    'azure openai':             'aws/azure',
    'google cloud platform':    'aws/azure',
    'google cloud':             'aws/azure',
    'ai foundry':               'aws/azure',
    'sagemaker':                'aws/azure',
    'bedrock':                  'aws/azure',
    'gcp':                      'aws/azure',
    'lambda':                   'aws/azure',
    'ec2':                      'aws/azure',
    's3':                       'aws/azure',
    
    'node js':                  'node.js',
    'nodejs':                   'node.js',
    'golang':                   'go',
    'rustlang':                 'rust',
    'bash scripting':           'bash',
    'shell scripting':          'bash',
    'ts':                       'typescript',
    'mongo':                    'mongodb',
    'mongo db':                 'mongodb',
    'rest api':                 'rest',
    'restful':                  'rest',
    'oauth':                    'oauth 2.0',
    'oauth2':                   'oauth 2.0',
}

# Canonical label buckets used by data preparation and inference.
# Aliases map into labels that already exist in the v2 vocabulary. The goal is
# to avoid spending separate output neurons on the same underlying skill.
CANONICAL_LABEL_MAP = {
    # AI / GenAI / LLMs
    # AI/ML parent bucket pools sparse synonymous labels together.
    "ai": "ai/ml",
    "ai tools": "ai/ml",
    "ai/ml": "ai/ml",
    "artificial intelligence": "ai/ml",
    "machine learning": "ai/ml",
    "machine-learning": "ai/ml",
    "ml": "ai/ml",
    # .NET ecosystem variants share one canonical parent label.
    ".net core": ".net",
    "asp.net core": ".net",
    "asp.net": ".net",
    "asp.net mvc": ".net",
    "asp.net web api": ".net",
    ".net framework": ".net",
    "dotnet core": ".net",
    "generative ai": "genai",
    "gen ai": "genai",
    "frontier model": "genai",
    "foundation model": "genai",
    "gemini": "genai",
    "claude": "genai",
    "gpt": "genai",
    "large language models": "llms",
    "large language model": "llms",
    "llm": "llms",
    # Agents / agent frameworks
    "ai agents": "agents",
    "multi-agent": "agents",
    "multi agent": "agents",
    "agentic": "agents",
    "autogen": "agents",
    "crewai": "agents",
    "llamaindex": "agents",
    "copilot": "agents",
    # Cloud
    "aws": "aws/azure",
    "azure": "aws/azure",
    "microsoft azure": "aws/azure",
    "amazon web services": "aws/azure",
    "gcp": "aws/azure",
    "google cloud": "aws/azure",
    "google cloud platform": "aws/azure",
    "azure openai": "aws/azure",
    "ai foundry": "aws/azure",
    "sagemaker": "aws/azure",
    "bedrock": "aws/azure",
    "lambda": "aws/azure",
    "ec2": "aws/azure",
    "s3": "aws/azure",
    "cloud computing": "cloud",
    "cloud environments": "cloud",
    "cloud platforms": "cloud",
    "public cloud": "cloud",
    "cloud infrastructure": "cloud",
    "cloud-native": "cloud",
    # Data / analytics
    "data analysis": "data analytics",
    "analytics": "data analytics",
    "reporting": "data analytics",
    "dashboards": "data analytics",
    "data processing": "data engineering",
    "data pipelines": "data engineering",
    "ingestion pipelines": "data engineering",
    "etl": "data engineering",
    "elt": "data engineering",
    # Data platforms / SQL ecosystem
    "postgres": "sql",
    "postgresql": "sql",
    "mysql": "sql",
    "oracle": "sql",
    "snowflake": "sql",
    "databricks": "sql",
    "trino": "sql",
    "nosql": "databases",
    "mongo": "mongodb",
    "mongo db": "mongodb",
    # Spark ecosystem
    "apache spark": "spark",
    # Kubernetes ecosystem
    "k8s": "kubernetes",
    "helm": "kubernetes",
    "eks": "kubernetes",
    "aks": "kubernetes",
    "gke": "kubernetes",
    # CI/CD ecosystem
    "continuous integration": "ci/cd",
    "continuous deployment": "ci/cd",
    "continuous delivery": "ci/cd",
    "cicd": "ci/cd",
    "github actions": "ci/cd",
    "gitlab ci": "ci/cd",
    "jenkins": "ci/cd",
    "azure devops": "ci/cd",
    "gitops": "ci/cd",
    # Version-control aliases
    "version control": "git",
    "source control": "git",
    "gitlab": "git",
    "github": "git",
    "bitbucket": "git",
    # Containers
    "containerization": "docker",
    "containerized": "docker",
    "containerize": "docker",
    "containeriz": "docker",
    # API / service terminology
    "api": "apis",
    "rest": "apis",
    "rest api": "apis",
    "rest apis": "apis",
    "restful": "apis",
    "web services": "apis",
    "cloud apis": "apis",
    "cloud provider apis": "apis",
    "sdks": "apis",
    # Frontend framework aliases
    "react.js": "react",
    "react native": "react",
    "node": "node.js",
    "nodejs": "node.js",
    "node js": "node.js",
    "nextjs": "next.js",
    "vue.js": "vue",
    # Power BI spelling variants
    "powerbi": "power bi",
    # Language spelling variants
    "golang": "go",
    "rustlang": "rust",
    "ts": "typescript",
    "csharp": "c#",
    "dotnet": ".net",
    # Shell aliases
    "shell scripting": "bash",
    "bash scripting": "bash",
    "powershell scripting": "powershell",
    # ML-specific child concepts remain separate; their parent is ai/ml.
    "machine-learning": "ai/ml",
    "ml": "ai/ml",
    "deep neural networks": "deep learning",
    "tensorflow/pytorch": "deep learning",
    # Vector DB aliases
    "vector search": "vectordb",
    "vector db": "vectordb",
    "vector dbs": "vectordb",
    "vector databases": "vectordb",
    "vector database": "vectordb",
    "vector store": "vectordb",
    "embedding store": "vectordb",
    # Backend / architecture aliases
    "backend services": "backend",
    "backend engineering": "backend",
    "full stack": "full-stack",
    "micro-service": "microservices",
    "micro-services": "microservices",
    # Security aliases
    "security telemetry": "telemetry",
    # Observability aliases
    "monitoring": "observability",
    "audit logs": "observability",

    # Excel aliases and proficiency wording.
    "advanced excel": "excel",
    "microsoft excel": "excel",
    "ms excel": "excel",

    # SEO specializations and wording variants share one broad SEO target.
    # SEO tools/products are intentionally kept separate where they identify
    # a concrete product rather than the general SEO competency.
    "search engine optimization": "seo",
    "on-page seo": "seo",
    "off-page seo": "seo",
    "technical seo": "seo",
    "local seo": "seo",
    "international seo": "seo",
    "seo fundamentals": "seo",
    "seo strategy": "seo",
    "seo best practices implementation": "seo",
    "seo performance tracking": "seo",
    "seo reporting": "seo",
    "seo reporting tools": "seo",
    "seo tools": "seo",
    "seo audits": "seo",
    "technical seo audits": "seo",
    "ai-powered seo": "seo",
    "ai seo tools": "seo",

    # Analytics product naming variants.
    "ga4": "google analytics",
    "google analytics (ga4)": "google analytics",
    "google analytics 4": "google analytics",
    "search console": "google search console",

    # Office suite naming variants. Individual Word/PowerPoint skills remain
    # separate from the broader Microsoft Office competency.
    "ms office": "microsoft office",
    "microsoft office suite": "microsoft office",
    "office 365": "microsoft 365",
    "ms word": "microsoft word",

    # Google productivity-suite naming variants.
    "g suite": "google workspace",
    "gsuite": "google workspace",
    "google suite": "google workspace",

    # CRM naming variants.
    "customer relationship management": "crm",
    "crm systems": "crm",
    "crm tools": "crm",

    # Identity and access management wording variants.
    "identity & access management": "identity and access management",
    "iam": "identity and access management",

    # Audit/auditing are grammatical variants; retain domain-specific audit
    # labels such as IT audit, internal audit and financial auditing.
    "auditing": "audit",
    "auditing methodologies": "audit methodologies",
    "audit methodologies": "audit methodologies",
    "auditing procedures": "audit procedures",
    "internal auditing": "internal audit",
    "it auditing": "it audit",

    # Communication wording variants.
    "communication skills": "communication",

    # Common spelling and formatting variants.
    "corel draw": "coreldraw",
    "full-stack development": "full-stack",
    "full stack development": "full-stack",
    "nodejs": "node.js",
    "node js": "node.js",

    # Aggressive office-productivity consolidation. Individual application
    # distinctions are intentionally pooled into one competency-family label.
    "microsoft office": "office productivity",
    "microsoft office suite": "office productivity",
    "ms office": "office productivity",
    "microsoft 365": "office productivity",
    "office 365": "office productivity",
    "excel": "office productivity",
    "advanced excel": "office productivity",
    "microsoft excel": "office productivity",
    "ms excel": "office productivity",
    "word": "office productivity",
    "microsoft word": "office productivity",
    "ms word": "office productivity",
    "powerpoint": "office productivity",
    "microsoft powerpoint": "office productivity",
    "sheets": "office productivity",
    "google sheets": "office productivity",
    "google docs": "office productivity",
    "google slides": "office productivity",
    "google workspace": "office productivity",
    "g suite": "office productivity",
    "gsuite": "office productivity",
    "google suite": "office productivity",
    "spreadsheets": "office productivity",
    "outlook": "office productivity",
    "visio": "office productivity",

    # SEO competency family: specializations and commonly named SEO tools.
    "ahrefs": "seo",
    "semrush": "seo",
    "moz": "seo",
    "moz pro": "seo",
    "screaming frog": "seo",
    "screaming frog seo spider": "seo",
    "yoast seo": "seo",
    "google search console": "seo",
    "search console": "seo",
    "on-page seo": "seo",
    "off-page seo": "seo",
    "technical seo": "seo",
    "local seo": "seo",
    "international seo": "seo",
    "seo audits": "seo",
    "technical seo audits": "seo",
    "seo reporting": "seo",
    "seo tools": "seo",

    # Web analytics spelling variants.
    "website analytics": "web analytics",
    "digital analytics": "web analytics",
    "google analytics 4": "google analytics",
    "google analytics (ga4)": "google analytics",
    "ga4": "google analytics",

    # Product-name and spelling aliases.
    "adobe premiere": "adobe premiere pro",
    "after effects": "adobe after effects",
    "mssql": "sql server",
    "microsoft sql server": "sql server",
    "t-sql": "sql",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "mongo db": "mongodb",
    "nodejs": "node.js",
    "node js": "node.js",
    "react.js": "react",
    "vue.js": "vue",
    "nextjs": "next.js",
    "argocd": "argo cd",

    # Software/product aliases: preserve the best-supported canonical label.
    "photoshop": "adobe photoshop",

    # REST Assured spelling variants.
    "restassured": "rest assured",

    # STAAD.Pro product-name variants.
    "staad pro": "staad",
    "staad.pro": "staad",
    "staadpro": "staad",

    # UI/UX competency wording variants.
    "ui/ux design": "ui/ux",

    # Remove noisy fragments by pooling them into existing parent competencies.
    # These aliases are applied to the source labels before support counting.
    "porstgresql": "sql",
    "postgresql": "sql",
    "postgres": "sql",
    "pgvector": "sql",
    "database": "databases",
    "db": "databases",
    "models": "ai/ml",
    "model": "ai/ml",
    "deployment": "devops",
    "deployments": "devops",
    "model deployment": "mlops",
    "model deployment pipelines": "mlops",
    "platform": "platform engineering",
    "platforms": "platform engineering",
    "fastapi": "backend",
    "flask": "backend",
    "django": "backend",
    "express": "backend",
    "express.js": "backend",
    "spring boot": "backend",
    "search engine": "ai search",
    "search engines": "ai search",
    "information retrieval": "ai search",

    # Clean-up of noisy / overly granular labels. Pool these into existing
    # parent competencies so they do not consume separate classifier outputs.
    # Infrastructure-as-code and automation belong under Platform Engineering.
    "infrastructure-as-code": "platform engineering",
    "infrastructure as code": "platform engineering",
    "infrastructure automation": "platform engineering",
    "iac": "platform engineering",

    # AI search / retrieval / vector-search terminology shares the existing
    # Vector DB umbrella label.
    "ai search": "vectordb",
    "vector search": "vectordb",
    "vector retrieval": "vectordb",
    "information retrieval": "vectordb",
    "search engine": "vectordb",
    "search engines": "vectordb",
    "azure ai search": "vectordb",
    "vector database": "vectordb",
    "vector databases": "vectordb",
    "vector store": "vectordb",
    "embedding store": "vectordb",

    # Code review is a software-engineering practice, not a standalone skill.
    "code review": "software engineering",
    "code reviews": "software engineering",
    "code quality": "software engineering",

    # Security specializations are pooled into the existing Security label.
    "ai security": "security",
    "api security": "security",
    "application security": "security",
    "cloud security": "security",
    "cloud security tools": "security",
    "container security": "security",
    "cybersecurity": "security",
    "data security": "security",
    "endpoint security": "security",
    "information security": "security",
    "mobile security": "security",
    "network security": "security",
    "security analysis": "security",
    "security architecture": "security",
    "security assessments": "security",
    "security automation": "security",
    "security best practices": "security",
    "security controls": "security",
    "security engineering": "security",
    "security frameworks": "security",
    "security incident response": "security",
    "security monitoring": "security",
    "security operations": "security",
    "security platform": "security",
    "security policies": "security",
    "security testing": "security",
    "security tooling": "security",

    # CI/CD and DevOps variants use the existing CI/CD / DevOps labels.
    "ci/cd pipelines": "ci/cd",
    "github pipelines": "ci/cd",
    "devops monitoring": "devops",

    # Consolidate framework/tool-specific noise into broad, reusable skills.
    # Aliases are pooled before support counting; model keys remain lowercase.
    "fastapi": "apis",
    "fast api": "apis",
    "flask": "python",
    "django": "python",
    "pydantic": "python",
    "uvicorn": "apis",
    "gunicorn": "apis",
    "starlette": "apis",
    "express": "apis",
    "express.js": "apis",
    "swagger": "apis",
    "openapi": "apis",
    "api development": "apis",
    "api development frameworks": "apis",
    "claude code": "ai tooling",
    "cursor": "ai tooling",
    "codex": "ai tooling",
    "github copilot": "ai tooling",
    "copilot": "ai tooling",
    "langchain": "ai tooling",
    "langgraph": "ai tooling",
    "vector db": "vectordb",
    "vector dbs": "vectordb",
    "vector database": "vectordb",
    "vector databases": "vectordb",
    "vector store": "vectordb",
    "vector stores": "vectordb",
    "embedding database": "vectordb",
    "embedding databases": "vectordb",
    "embedding store": "vectordb",
    "chromadb": "vectordb",
    "chroma db": "vectordb",
    "pinecone": "vectordb",
    "weaviate": "vectordb",
    "qdrant": "vectordb",
    "faiss": "vectordb",
    "milvus": "vectordb",


    # v11: consolidate framework / tool names into broad skill families.
    # FastAPI and related web frameworks are API skills; Python libraries
    # remain under Python; infrastructure automation tools share one bucket.
    "terraform": "platform engineering",
    "terraform cloud": "platform engineering",
    "terraform enterprise": "platform engineering",
    "terraform modules": "platform engineering",
    "terragrunt": "platform engineering",
    "opentofu": "platform engineering",
    "ansible": "platform engineering",
    "pulumi": "platform engineering",
    "cloudformation": "platform engineering",
    "aws cloudformation": "platform engineering",
    "packer": "platform engineering",
    "chef": "platform engineering",
    "puppet": "platform engineering",
    "saltstack": "platform engineering",
    "crossplane": "platform engineering",
    "infrastructure provisioning": "platform engineering",
    "infrastructure as code tools": "platform engineering",

    # API-specific subskills and tooling are represented by the broad APIs label.
    "api design": "apis",
    "api integrations": "apis",
    "api integration": "apis",
    "api testing": "apis",
    "api development": "apis",
    "api gateway": "apis",
    "api gateways": "apis",
    "web api": "apis",
    "web apis": "apis",
    "restful apis": "apis",
    "postman": "apis",

    # Python ecosystem frameworks / validation libraries use the Python bucket.
    "pydantic": "python",
    "marshmallow": "python",
    "sqlalchemy": "python",
    "pytest": "python",
    "py test": "python",

    # Keep Security as the broad parent category; fold common variants into it.
    "cyber security": "security",
    "cybersecurity": "security",
    "information security": "security",
    "infosec": "security",
    "application security": "security",
    "appsec": "security",
    "cloud security": "security",
    "network security": "security",
    "endpoint security": "security",
    "data security": "security",
    "security engineering": "security",
    "security operations": "security",
    "security testing": "security",

    # Normalize vector database wording to the existing Vector DB bucket.
    "vector db": "vectordb",
    "vector databases": "vectordb",
    "vector database": "vectordb",
    "vector stores": "vectordb",
    "embedding database": "vectordb",
    "embedding databases": "vectordb",

}
 
 
 
def canonicalize_skill_text(text: str) -> str:
    """Normalize aliases and canonical skill buckets in free-form text."""
    import re

    text = str(text or "").lower()
    synonym_items = sorted(SYNONYM_MAP.items(), key=lambda x: -len(x[0]))
    if synonym_items:
        pattern = re.compile(
            r"(?<![\\w])(?:"
            + "|".join(re.escape(phrase) for phrase, _ in synonym_items)
            + r")(?![\\w])"
        )
        lookup = dict(synonym_items)
        text = pattern.sub(lambda match: lookup[match.group(0)], text)

    bucket_items = sorted(CANONICAL_LABEL_MAP.items(), key=lambda x: -len(x[0]))
    if bucket_items:
        pattern = re.compile(
            r"(?<![\\w])(?:"
            + "|".join(re.escape(phrase) for phrase, _ in bucket_items)
            + r")(?![\\w])"
        )
        lookup = dict(bucket_items)
        text = pattern.sub(lambda match: lookup[match.group(0)], text)
    return text


# v12: consolidate common Java/AWS backend labels into coherent skill families.
# These aliases are pooled before support counting and are also applied to
# the source text, so training and inference use the same output taxonomy.
SYNONYM_MAP.update({
    # Override the former shared cloud-provider bucket so provider identity is
    # retained for new training data.
    "microsoft azure": "azure",
    "azure openai": "azure",
    "ai foundry": "azure",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "gcp": "gcp",
    "amazon web services": "aws cloud",
    "aws cloud": "aws cloud",
    "aws services": "aws cloud",
    "aws ec2": "aws cloud",
    "aws s3": "aws cloud",
    "aws lambda": "aws cloud",
    "aws rds": "aws cloud",
    "aws cloudwatch": "aws cloud",
    "amazon cloudwatch": "aws cloud",
    "aws sns": "aws cloud",
    "aws sqs": "aws cloud",
    "aws api gateway": "aws cloud",
    "aws iam": "aws cloud",
})

CANONICAL_LABEL_MAP.update({
    # Java versions and Java backend ecosystem.
    "java 8": "java",
    "java 11": "java",
    "java 17": "java",
    "java 21": "java",
    "core java": "java",
    "java programming": "java",
    "spring framework": "spring",
    "spring boot": "spring",
    "spring mvc": "spring",
    "spring web": "spring",
    "spring data": "spring",
    "spring security": "spring",
    "spring cloud": "spring",

    # AWS services roll up to one AWS/cloud-provider competency.
    "amazon aws": "aws/azure",
    "aws cloud": "aws/azure",
    "aws services": "aws/azure",
    "aws ec2": "aws/azure",
    "aws s3": "aws/azure",
    "aws lambda": "aws/azure",
    "aws rds": "aws/azure",
    "aws cloudwatch": "aws/azure",
    "cloudwatch": "aws/azure",
    "amazon cloudwatch": "aws/azure",
    "sns": "aws/azure",
    "sqs": "aws/azure",
    "amazon sns": "aws/azure",
    "amazon sqs": "aws/azure",
    "aws sns": "aws/azure",
    "aws sqs": "aws/azure",
    "api gateway": "aws/azure",
    "aws api gateway": "aws/azure",
    "aws iam": "aws/azure",
    "aws identity and access management": "aws/azure",

    # Database engines and database types form one broad database competency.
    "sql": "databases",
    "sql database": "databases",
    "sql databases": "databases",
    "mysql": "databases",
    "postgresql": "databases",
    "postgres": "databases",
    "microsoft sql server": "databases",
    "sql server": "databases",
    "oracle database": "databases",
    "nosql": "databases",
    "mongodb": "databases",
    "cassandra": "databases",
    "relational databases": "databases",
    "database management": "databases",

    # API and service architecture wording variants.
    "rest api": "rest",
    "rest apis": "rest",
    "restful api": "rest",
    "restful apis": "rest",
    "restful services": "rest",
    "rest api development": "rest",
    "microservices architecture": "microservices",
    "microservice architecture": "microservices",
    "microservices-based applications": "microservices",
    "backend development": "backend",
    "java backend development": "backend",

    # Delivery practices and tools.
    "agile": "agile",
    "scrum": "agile",
    "agile/scrum": "agile",
    "agile methodology": "agile",
    "scrum methodology": "agile",
    "continuous integration": "ci/cd",
    "continuous delivery": "ci/cd",
    "continuous deployment": "ci/cd",
    "ci/cd pipelines": "ci/cd",
    "jenkins": "ci/cd",
    "maven": "build tools",
    "apache maven": "build tools",
    "terraform": "platform engineering",
    "cloudformation": "platform engineering",
    "aws cloudformation": "platform engineering",
    "infrastructure as code": "platform engineering",
})



# v14: consolidate overlapping output labels while keeping distinct skills distinct.
# These mappings run before support counting and are reused for inference text.
CANONICAL_LABEL_MAP.update({
    # Keep Java and Spring as two meaningful, independently named competencies.
    "java backend": "java",
    "java backend development": "java",
    "java 8": "java",
    "java 11": "java",
    "java 17": "java",
    "java 21": "java",
    "core java": "java",
    "java programming": "java",
    "spring framework": "spring",
    "spring boot": "spring",
    "spring mvc": "spring",
    "spring web": "spring",
    "spring data": "spring",
    "spring security": "spring",
    "spring cloud": "spring",

    # REST is a form of API; use one output label for REST/API variants.
    "api": "apis",
    "apis": "apis",
    "rest": "apis",
    "rest api": "apis",
    "rest apis": "apis",
    "restful": "apis",
    "restful api": "apis",
    "restful apis": "apis",
    "rest api development": "apis",
    "web api": "apis",
    "web apis": "apis",
    "web services": "apis",
    "api design": "apis",
    "api development": "apis",
    "api integration": "apis",
    "api integrations": "apis",
    "api testing": "apis",
    "postman": "apis",

    # Pool SQL dialects and database-engine variants into one database label.
    "sql": "sql",
    "sql database": "sql",
    "sql databases": "sql",
    "databases": "sql",
    "database": "sql",
    "database management": "sql",
    "mysql": "sql",
    "postgres": "sql",
    "postgresql": "sql",
    "microsoft sql server": "sql",
    "sql server": "sql",
    "oracle database": "sql",
    "nosql": "sql",
    "mongodb": "sql",
    "mongo": "sql",
    "mongo db": "sql",
    "cassandra": "sql",
    "relational databases": "sql",

    # AWS and Azure share the requested cloud-provider output bucket.
    "aws": "aws/azure",
    "amazon aws": "aws/azure",
    "amazon web services": "aws/azure",
    "aws cloud": "aws/azure",
    "aws services": "aws/azure",
    "aws ec2": "aws/azure",
    "ec2": "aws/azure",
    "aws s3": "aws/azure",
    "s3": "aws/azure",
    "aws lambda": "aws/azure",
    "lambda": "aws/azure",
    "aws rds": "aws/azure",
    "rds": "aws/azure",
    "cloudwatch": "aws/azure",
    "aws cloudwatch": "aws/azure",
    "amazon cloudwatch": "aws/azure",
    "sns": "aws/azure",
    "sqs": "aws/azure",
    "amazon sns": "aws/azure",
    "amazon sqs": "aws/azure",
    "aws sns": "aws/azure",
    "aws sqs": "aws/azure",
    "api gateway": "aws/azure",
    "aws api gateway": "aws/azure",
    "iam": "aws/azure",
    "aws iam": "aws/azure",
    "aws identity and access management": "aws/azure",
    "azure": "aws/azure",
    "microsoft azure": "aws/azure",
    "azure openai": "aws/azure",
    "aws/azure": "aws/azure",

    # CI and CI/CD are the same pipeline competency; keep build tools separate.
    "ci": "ci/cd",
    "ci pipeline": "ci/cd",
    "ci pipelines": "ci/cd",
    "continuous integration": "ci/cd",
    "continuous delivery": "ci/cd",
    "continuous deployment": "ci/cd",
    "ci/cd pipelines": "ci/cd",
    "jenkins": "ci/cd",
    "github actions": "ci/cd",
    "gitlab ci": "ci/cd",
    "cicd": "ci/cd",

    # Agile/Scrum wording variants share one methodology label.
    "agile development": "agile",
    "agile methodology": "agile",
    "scrum": "agile",
    "agile/scrum": "agile",
    "scrum methodology": "agile",

    # Git providers and version-control terminology share Git.
    "version control": "git",
    "source control": "git",
    "github": "git",
    "gitlab": "git",
    "bitbucket": "git",

    # Preserve Docker and Kubernetes as distinct container/orchestration skills.
    "k8s": "kubernetes",
    "helm": "kubernetes",
    "eks": "kubernetes",
    "aks": "kubernetes",
    "gke": "kubernetes",
    "containerization": "docker",
    "containerized": "docker",
    "containerize": "docker",
    "containeriz": "docker",
})



# v15: collapse Java/Spring, APIs, database dialects, cloud services, and CI tooling
# These mappings intentionally override older, conflicting entries above.
# They are applied before label support counting and to JD text preprocessing.
SYNONYM_MAP.update({
    # Java and the Spring ecosystem are one requested classifier output.
    "spring framework": "java",
    "spring boot": "java",
    "spring mvc": "java",
    "spring web": "java",
    "spring webflux": "java",
    "spring data": "java",
    "spring security": "java",
    "spring cloud": "java",
    "spring batch": "java",
    "spring integration": "java",
    "spring": "java",
    "core java": "java",
    "java programming": "java",
    "java backend": "java",
    "java backend development": "java",
    "java 8": "java",
    "java 11": "java",
    "java 17": "java",
    "java 21": "java",
    "hibernate": "java",
    "spring jpa": "java",
    "jpa": "java",

    # REST and API terminology share one API competency.
    "restful apis": "apis",
    "restful api": "apis",
    "rest api": "apis",
    "rest apis": "apis",
    "restful": "apis",
    "rest": "apis",
    "web api": "apis",
    "web apis": "apis",
    "api development": "apis",
    "api design": "apis",
    "api integration": "apis",
    "api integrations": "apis",
    "backend integration": "apis",

    # AWS service names roll up to AWS/Azure. API Gateway is a cloud service,
    # while REST APIs remain under APIs.
    "amazon web services": "aws/azure",
    "amazon aws": "aws/azure",
    "aws cloud": "aws/azure",
    "aws services": "aws/azure",
    "aws ec2": "aws/azure",
    "ec2": "aws/azure",
    "aws s3": "aws/azure",
    "s3": "aws/azure",
    "aws lambda": "aws/azure",
    "lambda": "aws/azure",
    "aws rds": "aws/azure",
    "rds": "aws/azure",
    "aws cloudwatch": "aws/azure",
    "cloudwatch": "aws/azure",
    "amazon cloudwatch": "aws/azure",
    "aws sns": "aws/azure",
    "aws sqs": "aws/azure",
    "sns": "aws/azure",
    "sqs": "aws/azure",
    "api gateway": "aws/azure",
    "aws api gateway": "aws/azure",
    "aws iam": "aws/azure",
    "iam": "aws/azure",
    "aws identity and access management": "aws/azure",
    "microsoft azure": "aws/azure",

    # SQL dialects and relational/NoSQL database mentions share SQL.
    "mysql": "sql",
    "postgres": "sql",
    "postgresql": "sql",
    "microsoft sql server": "sql",
    "sql server": "sql",
    "oracle database": "sql",
    "nosql": "sql",
    "mongodb": "sql",
    "mongo db": "sql",
    "cassandra": "sql",
    "relational databases": "sql",
    "sql databases": "sql",
    "database management": "sql",
    "databases": "sql",
    "database": "sql",

    # CI and delivery pipeline tools share CI/CD. Maven remains a Java build
    # tool and is therefore grouped under Java for this compact taxonomy.
    "continuous integration": "ci/cd",
    "continuous delivery": "ci/cd",
    "continuous deployment": "ci/cd",
    "ci pipeline": "ci/cd",
    "ci pipelines": "ci/cd",
    "ci/cd pipelines": "ci/cd",
    "cicd": "ci/cd",
    "jenkins": "ci/cd",
    "gitlab ci": "ci/cd",
    "github actions": "ci/cd",
    "maven": "java",
    "apache maven": "java",

    # Keep GitHub distinct from Git/version control.
    "github": "github",
    "github issues": "github",
    "github discussions": "github",
    "git": "git",
    "git scm": "git",
    "version control": "git",
    "source control": "git",
    "gitlab": "git",
    "bitbucket": "git",
})

CANONICAL_LABEL_MAP.update({
    # Java + Spring framework family.
    "java": "java",
    "java 8": "java",
    "java 11": "java",
    "java 17": "java",
    "java 21": "java",
    "core java": "java",
    "java programming": "java",
    "java backend": "java",
    "java backend development": "java",
    "spring": "java",
    "spring framework": "java",
    "spring boot": "java",
    "spring mvc": "java",
    "spring web": "java",
    "spring webflux": "java",
    "spring data": "java",
    "spring security": "java",
    "spring cloud": "java",
    "spring batch": "java",
    "spring integration": "java",
    "hibernate": "java",
    "jpa": "java",
    "spring jpa": "java",
    "maven": "java",
    "apache maven": "java",

    # API family.
    "api": "apis",
    "apis": "apis",
    "rest": "apis",
    "rest api": "apis",
    "rest apis": "apis",
    "restful": "apis",
    "restful api": "apis",
    "restful apis": "apis",
    "web api": "apis",
    "web apis": "apis",
    "api design": "apis",
    "api development": "apis",
    "api integration": "apis",
    "api integrations": "apis",
    "backend integration": "apis",

    # Cloud-provider services.
    "aws": "aws/azure",
    "amazon aws": "aws/azure",
    "amazon web services": "aws/azure",
    "aws cloud": "aws/azure",
    "aws services": "aws/azure",
    "ec2": "aws/azure",
    "aws ec2": "aws/azure",
    "s3": "aws/azure",
    "aws s3": "aws/azure",
    "lambda": "aws/azure",
    "aws lambda": "aws/azure",
    "rds": "aws/azure",
    "aws rds": "aws/azure",
    "cloudwatch": "aws/azure",
    "aws cloudwatch": "aws/azure",
    "amazon cloudwatch": "aws/azure",
    "sns": "aws/azure",
    "sqs": "aws/azure",
    "aws sns": "aws/azure",
    "aws sqs": "aws/azure",
    "api gateway": "aws/azure",
    "aws api gateway": "aws/azure",
    "iam": "aws/azure",
    "aws iam": "aws/azure",
    "aws identity and access management": "aws/azure",
    "azure": "aws/azure",
    "microsoft azure": "aws/azure",
    "aws/azure": "aws/azure",

    # All database engines/types and SQL dialects use one requested output.
    "sql": "sql",
    "databases": "sql",
    "database": "sql",
    "database management": "sql",
    "sql database": "sql",
    "sql databases": "sql",
    "mysql": "sql",
    "postgres": "sql",
    "postgresql": "sql",
    "microsoft sql server": "sql",
    "sql server": "sql",
    "oracle database": "sql",
    "nosql": "sql",
    "mongodb": "sql",
    "mongo": "sql",
    "mongo db": "sql",
    "cassandra": "sql",
    "relational databases": "sql",

    # CI/CD family.
    "ci": "ci/cd",
    "ci pipeline": "ci/cd",
    "ci pipelines": "ci/cd",
    "ci/cd": "ci/cd",
    "ci/cd pipelines": "ci/cd",
    "continuous integration": "ci/cd",
    "continuous delivery": "ci/cd",
    "continuous deployment": "ci/cd",
    "cicd": "ci/cd",
    "jenkins": "ci/cd",
    "gitlab ci": "ci/cd",
    "github actions": "ci/cd",

    # Git and GitHub are deliberately separate labels.
    "git": "git",
    "git scm": "git",
    "version control": "git",
    "source control": "git",
    "gitlab": "git",
    "bitbucket": "git",
    "github": "github",
    "github issues": "github",
    "github discussions": "github",

    # Agile methodology variants.
    "agile": "agile",
    "agile development": "agile",
    "agile methodology": "agile",
    "scrum": "agile",
    "agile/scrum": "agile",
    "scrum methodology": "agile",
})
