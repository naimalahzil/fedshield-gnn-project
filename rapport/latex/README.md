# Versions LaTeX du rapport

| Dossier | Document | Guide suivi | PDF |
| --- | --- | --- | --- |
| `rapport_long/` | Rapport de projet (20 pages) | Guide de rédaction du rapport de projet IA | `main.pdf` |
| `mini_article/` | Mini-article IEEE Conference, deux colonnes (4 pages) | Guide méthodologique du mini-article IEEE 2026/2027 | `article.pdf` |

Chaque dossier est autonome (source `.tex`, `references.bib`, `figures/`) et peut être importé tel quel dans Overleaf.

Compilation locale :

```bash
latexmk -pdf main.tex      # dans rapport_long/
latexmk -pdf article.tex   # dans mini_article/
```

À compléter avant dépôt :

- noms des membres, encadrant et date (macros `\membres`, `\encadrant`, `\datedepot` en tête de `main.tex`) ;
- noms et adresses des auteurs dans `article.tex` (bloc `\author`) ;
- renommer les PDF : `rapport_projet_NomEquipe.pdf` et `MiniArticle_NomEquipe.pdf`.

Tous les chiffres viennent des fichiers de `results/`. Les références ont été vérifiées (titre, auteurs, année, venue) ; les auteurs doivent néanmoins les lire avant la soutenance.
