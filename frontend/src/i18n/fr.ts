/** All user-facing strings (French). */
export const fr = {
  title: "Prévision de la suite logistique",
  chooseA: "Choisir la valeur de A :",
  chooseHorizon: "Nombre d'étapes à l'avance :",
  run: "Exécuter le modèle",
  running: "Entraînement en cours…",
  epoch: (epoch: number, total: number) => `Époque ${String(epoch)} / ${String(total)}`,
  step: (n: number) => `Étape ${String(n)}`,
  actual: "Valeurs réelles",
  predicted: "Prédictions",
  mse: (value: string) => `Erreur quadratique moyenne : ${value}`,
  error: (message: string) => `Erreur : ${message}`,
  xAxis: "Étapes",
  yAxis: "Valeurs",
  chartTitle: "Données et prédictions",
} as const;
