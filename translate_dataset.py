import pandas as pd
import os

# File paths
input_file = "D:\\data_science_project\\social_media_influence\\Impacto dos Algoritmos das Redes Sociais no Comportamento de Consumo em Rondon do Pará (1).csv"
output_file = "D:\\data_science_project\\social_media_influence\\social_media_influence_english.csv"

# Translation Mappings
header_translations = {
    "Carimbo de data/hora": "Timestamp",
    "Caracterização Sociodemográficas.": "Sociodemographic Characterization",
    "2- Sexo:": "2- Sex",
    "3- Escolaridade": "3- Education Level",
    "4-  Ocupação principal:": "4- Main Occupation",
    "5- Renda mensal pessoal aproximada:": "5- Approximate Monthly Personal Income",
    "Uso de Redes Sociais": "Social Media Usage",
    "7- Tempo médio diário de uso das redes sociais": "7- Average Daily Social Media Usage Time",
    "8- Com que frequência você visualiza anúncios nas redes sociais?": "8- How often do you see ads on social media?",
    "9- Você já realizou alguma compra após ver um anúncio nas redes sociais?": "9- Have you ever made a purchase after seeing an ad on social media?",
    "Influência dos Algoritmos e Anúncios Personalizados": "Influence of Algorithms and Personalized Ads",
    "11- Percebo que os anúncios são adaptados ao meu comportamento de navegação.": "11- I perceive that ads are adapted to my browsing behavior.",
    "12- Os algoritmos me fazem ver produtos que despertam meu interesse de compra.": "12- Algorithms make me see products that spark my buying interest.",
    "13- Sinto que os algoritmos \"conhecem\" meus gostos e preferências.": "13- I feel that algorithms \"know\" my tastes and preferences.",
    "14- O conteúdo das redes sociais influencia minhas decisões de compra?": "14- Does social media content influence my purchasing decisions?",
    "15- Os anúncios personalizados aumentam minha probabilidade de comprar produtos.": "15- Personalized ads increase my probability of buying products.",
    "Influência de Influenciadores Digitais": "Influence of Digital Influencers",
    "17- As recomendações de influenciadores afetam minhas decisões de compra.": "17- Recommendations from influencers affect my purchasing decisions.",
    "18- Confio mais em produtos recomendados por influenciadores do que em propagandas tradicionais.": "18- I trust products recommended by influencers more than traditional advertisements.",
    "19- Já comprei produtos com base em recomendações de influenciadores nas redes sociais.": "19- I have bought products based on influencer recommendations on social media.",
    "Comportamento de Consumo Online": "Online Consumption Behavior",
    "21- O preço é o principal fator que me leva a optar por compras online.": "21- Price is the main factor that leads me to choose online shopping.",
    "22- A praticidade das compras online me faz comprar com mais frequência.": "22- The convenience of online shopping makes me buy more frequently.",
    "23- Considero as avaliações e comentários de outros consumidores antes de comprar.": "23- I consider reviews and comments from other consumers before buying.",
    "24- Já deixei de comprar em loja física porque encontrei melhor oferta nas redes sociais.": "24- I have stopped buying in a physical store because I found a better offer on social media.",
    "Comércio Local e Percepções Finais": "Local Commerce and Final Perceptions",
    "26- Gostaria que as lojas locais utilizassem mais as redes sociais para divulgar seus produtos.": "26- I would like local stores to use social media more to promote their products.",
    "27- Se as lojas locais anunciassem de forma personalizada, eu compraria delas.": "27- If local stores advertised in a personalized way, I would buy from them.",
    "28- As redes sociais podem ser usadas de forma positiva para fortalecer o comércio local.": "28- Social media can be used positively to strengthen local commerce."
}

value_translations = {
    # Ages
    "de 18 a 29 anos": "18 to 29 years",
    "de 30 a 39 anos": "30 to 39 years",
    "Menor de 18 anos": "Under 18 years",
    "de 40 a 49 anos": "40 to 49 years",
    "Mais de 50 anos": "Over 50 years",

    # Sex
    "Feminino": "Female",
    "Masculino": "Male",

    # Education
    "Ensino Superior": "Higher Education",
    "Ensino Médio": "High School",
    "Ensino Fundamental": "Elementary School",

    # Occupation
    "Estudante": "Student",
    "Trabalhador assalariado": "Salaried Worker",
    "Desempregado": "Unemployed",
    "Empreendedor": "Entrepreneur",

    # Income
    "Até 1 salário mínimo": "Up to 1 minimum wage",
    "De 1 a 2 salários": "1 to 2 minimum wages",
    "Acima de 3 salários": "Above 3 minimum wages",
    "De 2 a 3 salários": "2 to 3 minimum wages",

    # Time
    "Entre 1 e 3 horas": "Between 1 and 3 hours",
    "Entre 3 e 5 horas": "Between 3 and 5 hours",
    "Mais de 5 horas": "More than 5 hours",
    "Menos de 1 hora": "Less than 1 hour",

    # Frequency
    "Às vezes": "Sometimes",
    "Raramente": "Rarely",
    "Muito frequentemente": "Very frequently",
    "Frequentemente": "Frequently",
    "Nunca": "Never",
    "Sempre": "Always",

    # Binary
    "Sim": "Yes",
    "Não": "No",

    # Agreement
    "Concordo totalmente": "Strongly Agree",
    "Discordo totalmente": "Strongly Disagree",
    "Concordo Parcialmente": "Partially Agree",
    "Concordo parcialmente": "Partially Agree",
    "Concordo levemente": "Slightly Agree",
    "Discordo parcialmente": "Partially Disagree",
    "Discordo levemente": "Slightly Disagree",

    # Social Media / Misc
    "X antigo Twitter": "X (formerly Twitter)",
    "Whatszap": "WhatsApp",
    "Telegram e Pinterest": "Telegram and Pinterest",
    "Brawl stars": "Brawl Stars",
}

def translate_value(val):
    if not isinstance(val, str):
        return val
    
    parts = val.split(";")
    translated_parts = []
    for part in parts:
        part = part.strip()
        # Direct lookup or return original
        # Handle some edge cases with extra spaces if needed, but strip should cover most
        translated = value_translations.get(part, part)
        
        # Additional cleanup if translation failed but it looks like a platform name
        if translated == part:
             if part.lower() == "kwai":
                 translated = "Kwai"
        
        translated_parts.append(translated)
    
    return "; ".join(translated_parts)

try:
    df = pd.read_csv(input_file)
    
    # Translate Headers
    df.rename(columns=header_translations, inplace=True)
    
    # Translate Values
    for col in df.columns:
        # Skip timestamp column for value translation
        if col == "Timestamp":
            continue
        df[col] = df[col].apply(translate_value)
        
    df.to_csv(output_file, index=False)
    print(f"Successfully converted dataset to: {output_file}")
    
except Exception as e:
    print(f"Error: {e}")
