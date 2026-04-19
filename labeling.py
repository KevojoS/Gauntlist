label_map = {
    0: "nothing",
    22: "curl bad",
    51: "nothing",
    86: "pushup bad",
    96: "nothing",
    108: "pushup good",
    116: "nothing",
    141: "curl good",
    162: "nothing",
    199: "curl bad",
    219: "curl good",
    226: "nothing",
    236: "pushup good",
    238: "nothing",
    246: "curl good",
    248 : "nothing",
    250: "pushup bad",
    252: "nothing",
    260: "pushup good",
    263: "nothing",
    266: "pushup bad",
    271: "nothing",
    275: "curl bad",
    276: "nothing",
    279: "curl good",
    280: "nothing",
    281: "curl good",
    284: "nothing",
    293: "pushup good",
    297: "nothing",
    417: "curl good",
    425: "nothing",
    428: "curl bad",
    435: "nothing",
    441: "pushup good",
    445: "pushup bad",
    449: "nothing",
    457: "curl good",
    460: "curl bad",
    467: "nothing",
    484: "pushup bad",
    491: "nothing",
    497: "pushup bad",
    502: "nothing",
    509: "curl good",
    513: "curl bad",
    516: "nothing",
    554: "pushup good",
    562: "nothing", 
    578: "curl good",
    731: "curl bad",
    869: "pushup good",
    887: "pushup bad",
    908: "pushup good",
    917: "pushup bad",
    927: "pushup good",
    936: "pushup bad"

}
import pandas as pd
df = pd.read_csv("serial_log.csv")

# extract time + features
df["timestamp"] = df.iloc[:, 0].str.replace("s", "").astype(float)
features = df.iloc[:, 1:]

# assign labels per row
labels = []
keys = sorted(label_map.keys())

j = 0
current_label = label_map[keys[0]]

for i in range(len(df)):
    if j + 1 < len(keys) and i >= keys[j + 1]:
        j += 1
        current_label = label_map[keys[j]]
    labels.append(current_label)

df["label"] = labels
df.to_csv("labeled_data.csv", index=False)