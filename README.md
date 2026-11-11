# Genesis Dog Walking – Sequence Eval 005

Der **Unitree Go2** führt auf unebenem Terrain im Genesis-Simulator eine Folge
von Fahrkommandos aus: Anfahren, Beschleunigen, Abbremsen, Stoppen, Drehen auf
der Stelle und Kurvenfahrt. Die Kommandos wechseln **ohne Reset zwischen den Phasen**.

Gezeigt wird `trial_001.mp4` aus
`third_prototype/video/sequence_eval/EVAL_VIDEO_v005`, aufgenommen mit
`model_9999.pt` aus Run `config_B_v039` (Seed 100).

[![Unitree Go2 bei der Sequenzauswertung – zum Video](docs/eval-video-005/preview.jpg)](docs/eval-video-005/trial_001.mp4)

[▶ Video ansehen (MP4 · ca. 73 s)](docs/eval-video-005/trial_001.mp4)

## Kurze Analyse

**Alle 16 Phasen werden vollständig absolviert**, ohne vorzeitigen Abbruch.
Der Lauf umfasst 73 Sekunden einschließlich 2 Sekunden Anlaufzeit. Die
[Messdaten](docs/eval-video-005/metrics.json) zeigen bei niedrigen und mittleren
Geschwindigkeiten eine genaue Kommandofolge; bei 0,8 m/s nimmt der Vorwärtsfehler zu.
Die folgenden Mittelwerte beziehen sich auf die jeweilige Phase einschließlich
Kommandowechsel, gemessen im lokalen Roboterkoordinatensystem.

| Phase | Soll vorwärts | Ist im Mittel |
| --- | --- | --- |
| Anfahren | 0,2 m/s | 0,218 m/s |
| Beschleunigen auf 0,4 m/s | 0,4 m/s | 0,408 m/s |
| Beschleunigen auf 0,6 m/s | 0,6 m/s | 0,593 m/s |
| Rechtskurve bei 0,8 m/s | 0,8 m/s | 0,668 m/s |
| Geradeaus nach der Rechtskurve | 0,8 m/s | 0,627 m/s |
| Linkskurve bei 0,8 m/s | 0,8 m/s | 0,701 m/s |

Das Drehen auf der Stelle erreicht im Mittel **0,396 rad/s bei 0,4 rad/s Soll**.
Auch die Stopps gelingen: Beim letzten Stopp nach der schnellen Fahrt werden
6,4 cm zurückgelegt, bis erstmals ein durchgehend 0,5 Sekunden langes Fenster
innerhalb der Stopptoleranzen erreicht ist (Betrag der XY-Geschwindigkeit
≤ 0,05 m/s und Betrag der Drehgeschwindigkeit ≤ 0,1 rad/s).

Der Lauf zeigt damit erfolgreiche Kommandowechsel und Stabilität über die
gesamte Sequenz. Die größte Schwäche bleibt das Geschwindigkeitstracking
bei schneller Fahrt und in Kurven. Das Ergebnis beschreibt einen einzelnen
Versuch auf dem verwendeten Terrain.

![Soll- und Ist-Geschwindigkeiten sowie Fahrspur der vollständigen Sequenz](docs/eval-video-005/trial_001.png)
