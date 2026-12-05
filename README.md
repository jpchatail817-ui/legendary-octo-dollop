# csv-analyst

Agent analyste de données conversationnel construit avec le SDK Agent de Mistral (`mistralai-agents`).

L'utilisateur fournit un lien vers un fichier CSV dans son Google Drive et pose des questions en langage naturel. L'agent utilise le connecteur `google_drive_mcp` (connexion Google Drive de l'utilisateur) pour télécharger le fichier, puis répond exclusivement via quatre outils fixes, sans aucune exécution de code arbitraire (aucun sandbox) :

- `load_csv` : charge le contenu CSV dans la session ;
- `describe_columns` : décrit chaque colonne (type, manquants, statistiques) ;
- `filter_rows` : filtre les lignes selon une condition simple ;
- `group_aggregate` : calcule des agrégats par groupe (count, sum, mean, min, max, median, nunique).

La mémoire de la conversation (fichier, questions de suivi) est conservée par la session déployée sur Mistral Cloud.

## Déploiement

Déploiement géré Mistral Cloud (Mistral-managed) : le build part de ce dépôt GitHub (`Dockerfile`) et le worker est exécuté par Mistral.

## Utilisation

- Dans Vibe : discuter avec l'agent déployé par son nom `csv-analyst` (lien « Try the agent » fourni après le déploiement, ou `Agent.load_from(agent_name="csv-analyst")`).
- En CLI : `mistral agents chat csv-analyst` (avec une clé API Mistral ayant accès au workspace).
