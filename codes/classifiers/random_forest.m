function [rocX, rocY, meanAUC , ci95_rf ] =random_forest (X,y);

y = categorical(y);
cls = categories(y);
posClass = cls(end);

K = 10;
foldAUC_rf = zeros(K,1);

SEED = 1000;
rng(SEED, 'twister');  % Fix random seed for reproducibility
cvp = cvpartition(y,'KFold',K,'Stratify',true);

% Accumulators (labels and positive class scores)
yTrue_all   = [];
Score_all = [];   % posterior probabilities for the positive class (used for AUC)


% figure;
for f = 1:K
    tr = training(cvp, f);
    te = test(cvp, f);

    Xtr = X(tr, :);   ytr = y(tr);
    Xte = X(te, :);   yte = y(te);

    % Random Forest 
    rf = TreeBagger(100, Xtr, ytr, ...
        'Method','classification');  

    % Predict labels and class scores
    % - yhat: predicted class labels (type depends on input Y; may be categorical/cellstr)
    % - score: N-by-numClasses matrix of class posterior probabilities
    [yhat, score] = predict(rf, Xte);  % yhat: categorical labels, score: [N x numClasses]

    % Find the column of the score corresponding to the positive class
    % (the column order of score follows rf.ClassNames)
    [~, posIdx_rf] = ismember(posClass, rf.ClassNames);

    % Accumulate for pooled ROC/AUC
    yTrue_all   = [yTrue_all;   yte];
    Score_all = [Score_all; score(:, posIdx_rf)];

    % Fold-wise AUC
    [~ ,~ , ~, foldAUC_rf(f)] = perfcurve(yte, score(:, posIdx_rf), posClass);

end

% Pooled ROC/AUC: concatenate predictions from all folds (smoother ROC on small datasets)
% perfcurve inputs: true labels, scores, positive-class label
[rocX, rocY, rocT, rfAUC] = perfcurve(yTrue_all, Score_all, posClass);

meanAUC = mean(foldAUC_rf);
seAUC   = std(foldAUC_rf)/sqrt(K);
ci95_rf    = 1.96 * seAUC;
fprintf('RF AUC (mean±95%%CI): %.3f ± %.3f\n', meanAUC, ci95_rf)
end