"""
skills_data.py
----------------
Static knowledge base used across ResumeIQ:
- JOB_CATEGORIES         -> list of job categories the ML model predicts
- CATEGORY_SKILLS        -> ideal skill set expected for each category
- ALL_SKILLS             -> flattened, de-duplicated master skill list
- COURSE_RECOMMENDATIONS -> skill -> list of suggested learning resources
- SECTION_HEADERS        -> common resume section titles
- ACTION_VERBS           -> strong resume action verbs
- WEAK_VERBS_MAP         -> weak verbs -> stronger action-verb alternatives
- ROLE_PROFILES          -> short role descriptions used for TF-IDF similarity & explanations
"""

JOB_CATEGORIES = [
    "Data Science",
    "Web Development",
    "Android Development",
    "Software Engineering",
    "DevOps Engineering",
    "Database Administration",
    "Network Engineering",
    "UI/UX Design",
    "Business Analysis",
    "Human Resources",
]

CATEGORY_SKILLS = {
    "Data Science": [
        "python", "r", "sql", "machine learning", "deep learning", "pandas",
        "numpy", "scikit-learn", "tensorflow", "pytorch", "keras",
        "data visualization", "matplotlib", "seaborn", "power bi", "tableau",
        "statistics", "nlp", "computer vision", "feature engineering",
        "big data", "spark", "hadoop", "jupyter", "data cleaning", "etl",
    ],
    "Web Development": [
        "html", "css", "javascript", "react", "angular", "vue", "node.js",
        "express", "django", "flask", "php", "laravel", "rest api",
        "graphql", "mongodb", "mysql", "postgresql", "git", "bootstrap",
        "tailwind css", "typescript", "webpack", "responsive design", "ajax",
    ],
    "Android Development": [
        "java", "kotlin", "android studio", "xml", "sqlite", "firebase",
        "rest api", "mvvm", "jetpack compose", "gradle", "material design",
        "retrofit", "room database", "android sdk", "git", "unit testing",
    ],
    "Software Engineering": [
        "java", "c++", "python", "data structures", "algorithms",
        "object oriented programming", "system design", "git", "agile",
        "unit testing", "design patterns", "microservices", "rest api",
        "docker", "ci/cd", "linux", "sql", "debugging", "multithreading",
    ],
    "DevOps Engineering": [
        "docker", "kubernetes", "jenkins", "ci/cd", "aws", "azure", "gcp",
        "terraform", "ansible", "linux", "bash scripting", "git",
        "prometheus", "grafana", "nginx", "load balancing", "monitoring",
        "shell scripting", "cloud computing",
    ],
    "Database Administration": [
        "sql", "mysql", "postgresql", "oracle", "mongodb", "database design",
        "indexing", "query optimization", "backup and recovery", "etl",
        "data modeling", "stored procedures", "replication", "sql server",
        "nosql", "database security",
    ],
    "Network Engineering": [
        "networking", "tcp/ip", "cisco", "routing", "switching", "firewall",
        "vpn", "network security", "dns", "dhcp", "lan", "wan", "ccna",
        "wireshark", "load balancing", "network monitoring", "linux",
    ],
    "UI/UX Design": [
        "figma", "adobe xd", "sketch", "wireframing", "prototyping",
        "user research", "usability testing", "design thinking",
        "interaction design", "photoshop", "illustrator", "typography",
        "color theory", "responsive design", "accessibility",
    ],
    "Business Analysis": [
        "requirements gathering", "sql", "excel", "power bi", "tableau",
        "stakeholder management", "business process modeling", "jira",
        "agile", "scrum", "data analysis", "swot analysis", "uml",
        "gap analysis", "documentation", "communication",
    ],
    "Human Resources": [
        "recruitment", "onboarding", "payroll", "performance management",
        "employee relations", "hr policies", "talent acquisition",
        "hris", "compensation and benefits", "labor law",
        "conflict resolution", "training and development",
        "communication", "excel",
    ],
}

ALL_SKILLS = sorted({skill for skills in CATEGORY_SKILLS.values() for skill in skills})

COURSE_RECOMMENDATIONS = {
    skill: [
        f"{skill.title()} Fundamentals — Coursera",
        f"{skill.title()} Crash Course — Udemy",
        f"{skill.title()} Documentation & Official Tutorials",
    ]
    for skill in ALL_SKILLS
}

SECTION_HEADERS = [
    "experience", "work experience", "education", "skills",
    "projects", "certifications", "summary", "objective",
    "contact", "achievements", "publications", "languages",
]

ACTION_VERBS = [
    "achieved", "built", "created", "designed", "developed", "engineered",
    "implemented", "improved", "increased", "launched", "led", "managed",
    "optimized", "reduced", "resolved", "spearheaded", "streamlined",
    "collaborated", "automated", "delivered", "analyzed", "architected",
]

WEAK_VERBS_MAP = {
    "worked on": ["developed", "engineered", "built", "implemented"],
    "helped": ["collaborated on", "assisted in delivering", "supported"],
    "responsible for": ["managed", "led", "oversaw", "owned"],
    "did": ["executed", "completed", "performed", "delivered"],
    "made": ["created", "designed", "built", "produced"],
    "used": ["leveraged", "utilized", "applied"],
    "handled": ["managed", "coordinated", "resolved", "administered"],
    "assisted": ["supported", "collaborated with", "contributed to"],
    "participated in": ["contributed to", "collaborated in", "engaged in"],
    "tasked with": ["assigned to lead", "executed", "delivered"],
}

ROLE_PROFILES = {
    "Data Science": (
        "Builds predictive models, performs statistical analysis, data cleaning, "
        "feature engineering, machine learning, deep learning, NLP, and data visualization "
        "using Python, R, SQL, Pandas, NumPy, Scikit-learn, TensorFlow, and PyTorch."
    ),
    "Web Development": (
        "Designs and builds responsive web applications and REST APIs using HTML, CSS, "
        "JavaScript, TypeScript, React, Angular, Vue, Node.js, Django, Flask, PHP, "
        "MongoDB, MySQL, PostgreSQL, and Git."
    ),
    "Android Development": (
        "Develops native Android mobile applications using Java, Kotlin, Android Studio, "
        "Jetpack Compose, MVVM, XML, SQLite, Firebase, Retrofit, Room Database, and REST APIs."
    ),
    "Software Engineering": (
        "Designs, implements, tests, and maintains scalable software systems using Java, C++, "
        "Python, data structures, algorithms, OOP, system design, microservices, Git, Docker, "
        "CI/CD, Agile, and unit testing."
    ),
    "DevOps Engineering": (
        "Automates build, deployment, infrastructure, and monitoring pipelines using Docker, "
        "Kubernetes, Jenkins, CI/CD, AWS, Azure, GCP, Terraform, Ansible, Linux, Bash, "
        "Prometheus, Grafana, and Nginx."
    ),
    "Database Administration": (
        "Manages relational and NoSQL databases focusing on SQL, MySQL, PostgreSQL, Oracle, "
        "SQL Server, MongoDB, indexing, query optimization, ETL, backup and recovery, "
        "data modeling, replication, and database security."
    ),
    "Network Engineering": (
        "Configures, secures, and monitors computer networks using TCP/IP, Cisco, routing, "
        "switching, firewalls, VPN, DNS, DHCP, LAN/WAN, CCNA, Wireshark, load balancing, "
        "and network security."
    ),
    "UI/UX Design": (
        "Creates intuitive digital experiences through user research, wireframing, prototyping, "
        "usability testing, design thinking, interaction design, accessibility, typography, "
        "and tools like Figma, Adobe XD, and Sketch."
    ),
    "Business Analysis": (
        "Bridges business needs and technology through requirements gathering, stakeholder "
        "management, data analysis, SQL, Excel, Power BI, Tableau, Jira, Agile/Scrum, "
        "process modeling, UML, and gap analysis."
    ),
    "Human Resources": (
        "Supports talent acquisition, recruitment, onboarding, payroll, performance management, "
        "employee relations, HR policies, HRIS, compensation and benefits, labor law, "
        "conflict resolution, and training and development."
    ),
}