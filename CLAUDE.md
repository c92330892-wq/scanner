# Méthode de travail (demandée par l'utilisateur)

## Avant de valider une modification de code
1. **Relecture complète du code modifié, ligne par ligne, AVANT de dire que c'est fini** (pas seulement les tests) :
   - erreurs de logique, d'index, d'unités (%, ×, heures / bougies), de signe ;
   - regard vers le futur (look-ahead) : une donnée utilisée à l'instant T doit être publiée avant T ;
   - limites des API (nombre de requêtes, poids, historique disponible, hôtes bloqués depuis Streamlit Cloud) ;
   - cas limites : données absentes, NaN, cryptos non cotées, tickers en double, tokens cotés par 1000 (1000PEPE, kPEPE) ;
   - cohérence des textes affichés avec les calculs.
   - si le calcul de l'étude ou des stratégies change : augmenter etude.VERSION ou strategies.VERSION (l'app signale les résultats anciens).
2. Tests : test ciblé du changement + tests de non-régression de l'app (AppTest), pyflakes.
3. Dans la réponse : dire ce que la relecture a trouvé et corrigé, ou qu'elle n'a rien trouvé, et ce qui n'a pas pu être vérifié
   (ex. données réelles inaccessibles depuis l'environnement de test).

## Quand l'utilisateur colle un résultat de l'app
- Chercher les incohérences dans les chiffres et les corriger dans le code.

## Format des réponses
- En français, simple et court : verdict, Pourquoi (3-5 points), Niveaux, Pour toi.
- Résultats en % ou en € pour 10 € risqués (jamais « R »).
- Contraintes : ordres au marché et limites seulement (stop = alarme TradingView puis vente au marché), plateformes conformes MiCA.
