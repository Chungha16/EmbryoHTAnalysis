
% load feature list
T = readtable('featurelist.xlsx');
varNames = T.Properties.VariableNames;

% label (y)
y = T.Label;   % 1 <- matured, 0 <- arrested

% full feature set (X)
excludeVars = {'Label','Group','EmbryoID','EmbryoKey'};
featureVars_full = setdiff(varNames, excludeVars, 'stable');

isNum = varfun(@isnumeric, T(:, featureVars_full), 'OutputFormat', 'uniform');
featureVars_full = featureVars_full(isNum);

X = table2array(T(:, featureVars_full));
 
valid = all(~isnan(X),2) & ~isnan(y);
X = X(valid,:); %feature sets
y = y(valid,:); %labels


%% Model comparison (example)

% random forest (RF)
[rocX, rocY, meanAUC_rf , ci95_rf ] = random_forest (X, y);
figure(1); 
plot(rocX, rocY, 'LineWidth',2, 'Color', 'r'); hold on;
plot([0 1],[0 1],'k--');
xlabel('False Positive Rate'); ylabel('True Positive Rate');

% naïve Bayes (NB) 
[rocX, rocY, meanAUC_nb , ci95_nb ] =nb_classifier (X, y);
plot(rocX, rocY, 'LineWidth',2, 'Color', 'g'); hold on;

% support vector machine (SVM)
[rocX, rocY, meanAUC_svm , ci95_svm ] =svm_classifier (X,y);
plot(rocX, rocY, 'LineWidth',2, 'Color', 'b'); hold on;

%% Feature set comparison (example)

% feature set 
morphology_only = { ...
    't0002_CellNumber', ...
    't0002_MeanCellArea', ...
    't0002_CellAreaAsymmetry', ...
    't0002_ICCP'};

selected_HT = { ...
    't0003_NucleusNumber', ...
    't0002_CellRIHeterogeneity', ...
    't0003_MeanNuclearDisplacement', ...
    't0002_ICCP',...
    't0002_CellNumber',...
    't0002_MeanCellArea',...
    't0002_CellAreaAsymmetry'};

full_HT = featureVars_full;

    X_morph = table2array(T(:, morphology_only));
    X_selected = table2array(T(:, selected_HT));
    X_fullHT = table2array(T(:, full_HT));
    
    valid_morph = all(~isnan(X_morph),2) & ~isnan(T.Label);
    X_morph = X_morph(valid_morph,:);
    y_morph = T.Label(valid_morph);
    
    valid_selected = all(~isnan(X_selected),2) & ~isnan(T.Label);
    X_selected = X_selected(valid_selected,:);
    y_selected = T.Label(valid_selected);
    
    valid_full = all(~isnan(X_fullHT),2) & ~isnan(T.Label);
    X_fullHT = X_fullHT(valid_full,:);
    y_fullHT = T.Label(valid_full);

[rocX_morph, rocY_morph, meanAUC_morph, ci95_morph] = random_forest(X_morph, y_morph);
[rocX_full, rocY_full, meanAUC_full, ci95_full] = random_forest(X_fullHT, y_fullHT);
[rocX_sel, rocY_sel, meanAUC_sel, ci95_sel] = random_forest(X_selected, y_selected);


figure(2);
plot(rocX_morph, rocY_morph, 'LineWidth',2); hold on;
plot(rocX_full, rocY_full, 'LineWidth',2);
plot(rocX_sel, rocY_sel, 'LineWidth',2);
plot([0 1],[0 1],'k--');
xlabel('False Positive Rate'); ylabel('True Positive Rate');
title(sprintf('Feature set comparison using %s', bestModel));
legend({sprintf('Morphology-only (AUC=%.3f)', meanAUC_morph), ...
        sprintf('Full-HT (AUC=%.3f)', meanAUC_full), ...
        sprintf('Selected HT (AUC=%.3f)', meanAUC_sel), ...
        'Random'}, 'Location', 'SouthEast');

%% generate approxitaed single decision tree

featureNames_full = strrep(full_HT, '_', ' ');

approximated_tree = run_feature2tree_pipeline(X_fullHT, categorical(y_fullHT), featureNames_full, ...
    'K',10, 'NTREES',100, 'R',10, 'TOPK_CAND',8, 'TOP_FINAL',5, ...
    'SEED',1000, 'MaxNumSplits',8, 'MinLeafSize',max(2,round(size(X_fullHT,1)/60)));

