TP, FP, FN, TN = 85, 10, 15, 90

# OF everything predicted positive, how many are actually positive
#when i fire an alert,  how often am i right?

precision = TP / (TP + FP)

# of everything actually positive, how many did i catch?
# of all real positives, how many did i find?

recall = TP / (TP + FN)


# F1: Harmonic mean of precision and recall (punishes extreme values)
# WHY harmonic mean, not regular average?
# Regular: (0.9 + 0.1) / 2 = 0.5 looks decent
# Harmonic: 2*(0.9*0.1)/(0.9+0.1) = 0.18 shows the real problem
f1 = 2 * (precision * recall)/ (precision + recall)


print(precision)
print(recall)
print(f1)

from sklearn.metrics import classification_report

y_true = [0,1,2,1,0,1,1,0,2,1]
y_pred = [0,1,1,1,0,1,1,0,0,1]

print(classification_report(y_true, y_pred, target_names = ["cat", "dog", "bird"]))


