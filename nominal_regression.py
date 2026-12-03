import matplotlib.pyplot as plt
import statsmodels.api as sm
import pandas as pd
import numpy as np

# ---------- Daten ----------
df = pd.read_excel("Pfadianalyse.xlsx")


anzeige = ["Biberleiterin", "Wölflileiterin", "Pfadileiterin", "Pioleiterin", "Abteilungsleiterin"]
lei = df[df["Rollen"].isin(anzeige)].copy()
lei["Alter"] = lei["Alter in Jahren"].astype(float)
lei["weiblich"] = (lei["Amtliches Geschlecht"] == "weiblich").astype(int)
print(len(lei), "Leitende")
print(lei["Rollen"].value_counts())

farben = dict(zip(anzeige, plt.get_cmap("tab10").colors[:5]))

# ---------- Modell: multinomiale logistische Regression ----------
# Reihenfolge = Kodierung; die erste Kategorie (Pfadileiterin, grösste Gruppe) ist die Referenz
kategorien = ["Pfadileiterin", "Biberleiterin", "Wölflileiterin", "Pioleiterin", "Abteilungsleiterin"]
y = lei["Rollen"].map({k: i for i, k in enumerate(kategorien)})
X = sm.add_constant(lei[["Alter", "weiblich"]])
mn = sm.MNLogit(y, X).fit(maxiter=500)
print(mn.summary())

def vorhersage(alter, weiblich):
    """Wahrscheinlichkeit jeder Leitungsfunktion für gegebenes Alter und Geschlecht."""
    g = pd.DataFrame({"const": 1.0, "Alter": np.atleast_1d(alter).astype(float),
                      "weiblich": float(weiblich)})
    return pd.DataFrame(np.asarray(mn.predict(g)), columns=kategorien)

print(vorhersage(25, 0).round(2).T)   # Beispiel: männlich, 25 Jahre

# ---------- Grafik 1: Beschreibung der Daten ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# links: Alter nach Leitungsfunktion (Boxplot + einzelne Punkte)
daten = [lei.loc[lei["Rollen"] == k, "Alter"] for k in anzeige]
ax1.boxplot(daten, showfliers=False, widths=0.5)
rng = np.random.default_rng(0)
for i, (k, d) in enumerate(zip(anzeige, daten), start=1):
    ax1.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, color=farben[k], alpha=0.8, zorder=3)
ax1.set_xticks(range(1, len(anzeige) + 1))
ax1.set_xticklabels([f"{k}\n(n={len(d)})" for k, d in zip(anzeige, daten)])
plt.setp(ax1.get_xticklabels(), rotation=20, ha="right")
ax1.set_ylabel("Alter in Jahren")
ax1.set_title("Alter nach Leitungsfunktion")

# rechts: Geschlechterverteilung pro Funktion
zahlen = pd.crosstab(lei["Rollen"], lei["Amtliches Geschlecht"]).reindex(anzeige).fillna(0)
unten = np.zeros(len(anzeige))
for geschlecht, farbe in [("männlich", "#4c78a8"), ("weiblich", "#e45756")]:
    if geschlecht in zahlen:
        ax2.bar(anzeige, zahlen[geschlecht], bottom=unten, label=geschlecht, color=farbe)
        unten += zahlen[geschlecht].values
ax2.set_ylabel("Anzahl Personen")
ax2.set_title("Geschlecht nach Leitungsfunktion")
ax2.legend()
plt.setp(ax2.get_xticklabels(), rotation=20, ha="right")

fig.tight_layout()
plt.show()

# ---------- Grafik 2: vorhergesagte Wahrscheinlichkeiten ----------
alter_gitter = np.arange(lei["Alter"].min(), lei["Alter"].max() + 1)   # nur beobachteter Bereich
fig, achsen = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, (weiblich, titel) in zip(achsen, [(0, "männlich"), (1, "weiblich")]):
    p = vorhersage(alter_gitter, weiblich)
    for k in anzeige:
        ax.plot(alter_gitter, p[k], label=k, color=farben[k], linewidth=2)
    beobachtet = lei.loc[lei["weiblich"] == weiblich, "Alter"]
    ax.plot(beobachtet, np.full(len(beobachtet), -0.03), "|", color="black", alpha=0.5)  # Datenlage
    ax.set_title(f"Vorhergesagte Wahrscheinlichkeit – {titel}")
    ax.set_xlabel("Alter in Jahren")
    ax.set_ylim(-0.06, 1.02)
    ax.grid(alpha=0.3)
achsen[0].set_ylabel("Wahrscheinlichkeit")
achsen[1].legend(loc="upper right", fontsize=9)
fig.tight_layout()
plt.show()