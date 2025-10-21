% Machine learning analysis 

%load feature list
data = readmatrix('featurelist.xlsx');  

% feature (X)
X = data(:, 2:end);

% label (y)
y = data(:, 1); % 1<-matured 0 <- arrested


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


%% generate approxitaed single decision tree

featureNames = {'Cell RI heterogeneity','Mean cell 3D displacement','Cell spatial variability',...
                'Cell number','Mean cell area','Cell area asymmetry',...
                'ICCPs','Cytoplasm RI heterogeneity',...
                'Mean area of RFs','Nearest neighbor distance between RFs','The number of RFs per cytoplasm',...
                'Dry mass density of RFs','Cell dry mass density','Cytoplasm dry mass density',...
                'Nuclear dry mass density','Nuclear dry mass','Total nuclear dry mass',...
                'Mean nuclear 3D displacement','Nucleus number','Mean nuclear area',...
                'Nuclear area asymmetry','Nuclear volume','Nearest neighbor distance between nuclei'};

result = run_feature2tree_pipeline(X, y, featureNames, ...
    'K',10, 'NTREES',100, 'R',10, 'TOPK_CAND',8, 'TOP_FINAL',5, ...
    'SEED',1000, 'MaxNumSplits',8, 'MinLeafSize',max(2,round(size(X,1)/60)));

