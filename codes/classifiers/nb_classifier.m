function [rocX, rocY, meanAUC , ci95 ] = nb_classifier (X,y)

y = categorical(y);
cls = categories(y);
posClass = cls(end);

K = 10;
foldAUC = zeros(K,1);

SEED = 1000;
rng(SEED, 'twister');  % Fix random seed for reproducibility
cvp = cvpartition(y,'KFold',K,'Stratify',true);

% Accumulators (labels and positive-class scores)
yTrue_all   = [];
Score_all = [];   % posterior probabilities for the positive class (used for AUC)


% figure;
for f = 1:K
    tr = training(cvp, f);
    te = test(cvp, f);

    Xtr = X(tr, :);   ytr = y(tr);
    Xte = X(te, :);   yte = y(te);


    % Naive Bayes 
    nb = fitcnb(Xtr, ytr);

    % Return labels and scores together
    [yhat, score] = predict(nb, Xte);   % yhat: categorical labels, score: [N x numClasses] posterior probabilities

    % Find the column of the score corresponding to the positive class
    % (the column order of 'score' follows nb.ClassNames)
    [~, posIdx] = ismember(posClass, nb.ClassNames);

    % Accumulate for pooled ROC/AUC
    yTrue_all   = [yTrue_all;   yte];
    Score_all = [Score_all; score(:, posIdx)];

    % Fold-wise AUC
    [~ ,~ , ~, foldAUC(f)] = perfcurve(yte, score(:, posIdx), posClass);

end

% Pooled ROC/AUC: concatenate predictions from all folds (smoother ROC on small datasets)
% perfcurve inputs: true labels, scores, positive-class label
[rocX, rocY, rocT, rfAUC] = perfcurve(yTrue_all, Score_all, posClass);

meanAUC = mean(foldAUC);
seAUC   = std(foldAUC)/sqrt(K);
ci95    = 1.96 * seAUC;
fprintf('NB AUC (mean±95%%CI): %.3f ± %.3f\n', meanAUC, ci95)
end