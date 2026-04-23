%% Quantitative Analysis for data acquired at t = 36 h

% set directory
data_dir = ''; %file_directory
em_name = 'Exp1__em0008__time36h.h5'; %file_name

% meta info of the data
n_m = 1.3360; % medium RI
res_x = 0.175938293337822; % pixel size [um]
res_y = 0.175938293337822; % [um]
res_z = 1.093114018440247; % [um]

% Extract params 
params = [];
em_idx = 1;

% allocate embryo index 
params(em_idx).EmbryoName = em_name;

%load data
cd(data_dir)
ri = h5read(em_name, '/HT_data'); % HT data
    em_mask =  h5read(em_name, '/embryo_mask'); % 3D cell mask  
    nuc_mask = h5read(em_name, '/nuclear_mask'); % 3D cell mask  
mask_ri = ri.*single(em_mask);

params =[];
% Embryo-level Parameters 
    % data name
    params(em_idx).EmbryoName = em_name;

    % cell number
    params(em_idx).NucleusNumber = max(nuc_mask(:)); % cell number
    
    % center of mass of embryo
    numSlices = size(em_mask, 3);
    maskArea = zeros(numSlices, 1); 
        for z = 1:numSlices
            maskArea(z) = sum(em_mask(:, :, z), 'all'); 
        end        
        % find the slice of maxium area 
        [~, maxSlice] = max(maskArea);
    emCoM = CenterOfMass(mask_ri(:,:,maxSlice)); emCoM(3) = maxSlice;
    params(em_idx).emCoM = emCoM; % cell number

for nc_idx = 1: params(em_idx).NucleusNumber
    %%%%%%%%%%%%%%%%%%%%%%%%%%%
    %%%%%%%%% Nucleus %%%%%%%%%
    %%%%%%%%%%%%%%%%%%%%%%%%%%%            
    nc_mask = (nuc_mask == nc_idx); 
    
    % center of mass
    ncCoM = CenterOfMass (nc_mask.*ri);
    params(em_idx).nucleus(nc_idx).CoM = ncCoM; 

    % 
        [rows, cols] = find(max(nc_mask,[],3)); % 2D in-focus slice
        per_mask=permute(nc_mask,[3 1 2]);
        [per_rows,~] = find(max(per_mask,[],3));
        clear per_mask 

        padding = 20; 
        crop_pos = [min(rows)-padding, max(rows)+padding, min(cols)-padding, max(cols)+padding, min(per_rows)-padding, max(per_rows)+padding];
    
    % 
    cropped_raw_ri = ri(crop_pos(1):crop_pos(2), crop_pos(3):crop_pos(4), crop_pos(5):crop_pos(6));
    cropped_mask = nc_mask(crop_pos(1):crop_pos(2), crop_pos(3):crop_pos(4), crop_pos(5):crop_pos(6));
    cropped_nc = cropped_raw_ri.*cropped_mask;

    projected_nc = max(cropped_mask,[],3);        
   
    % Size
    nc_area = sum(projected_nc(:));
    nc_volume = sum(nc_mask(:));

    params(em_idx).nucleus(nc_idx).Area = nc_area; %project area
    params(em_idx).nucleus(nc_idx).Volume = nc_volume; %volume

    % dry mass
    ri_1d = cropped_nc(cropped_nc ~=0);
    vol = size(ri_1d,1); 
    ri_1d (ri_1d <n_m*10000) = n_m*10000; 
    
    ri_mean = mean(ri_1d);
    drymassdensity = (ri_mean-n_m*10000)*1000/0.18/10000; % nuclear dry mass density [mg/ml]
    drymass = drymassdensity * vol*res_x^3*0.001; % nuclear dry mass [pg]; 
    
    params(em_idx).nucleus(nc_idx).DrymassDensity = drymassdensity;
    params(em_idx).nucleus(nc_idx).Drymass = drymass;
 end

display([em_name ' : Processing Complete'])


%%%%%%%%%%%%%%%%%%%%%%
%%%% Feature List %%%%
%%%%%%%%%%%%%%%%%%%%%%

nuc = [params.nucleus];
%% nucleus number
ncNumber = [params.NucleusNumber]'; 

fprintf(['Nucleus Number: ' num2str(ncNumber) '\n'])
%% volume 
ncVolume = [nuc.Volume]'.*(res_x)^3; %[um^3]

em_idx = [0 cumsum(ncNumber')]+1;
nc_volume = zeros(size(ncNumber',2),1);
for i = 1: length(ncNumber)
    temp = ncVolume(em_idx(i):em_idx(i+1)-1);
    nc_volume(i,1) = mean(temp); % mean cell area [um^2]
end

fprintf(['Nucleus volume: ' num2str(nc_volume) 'um^3\n'])
%% nucleus dry mass density, dry mass, and RI heterogeneity 

DrymassDensity = [nuc.DrymassDensity]'; %[mg/ml]
Drymass = [nuc.Drymass]'; %[pg]; 
TotalDryMass = sum(Drymass(:)); %[pg]; 

fprintf(['Nuclear dry mass density: ' num2str(mean(DrymassDensity)) 'mg/ml\n'])
fprintf(['Nuclear dry mass: ' num2str(mean(Drymass)) 'pg\n'])
fprintf(['Nuclear total dry mass: ' num2str(TotalDryMass) 'pg\n'])

%% Z projected area tracker

ncArea = [nuc.Area]'.*(res_x)^2; %[um^2]

% embryo-level
nc_idx = [0 cumsum(ncNumber')]+1;
nuclear_area = zeros(size(ncNumber,2),2);

for i = 1: length(ncNumber)
    temp = ncArea(nc_idx(i):nc_idx(i+1)-1);
    nuclear_area(i,1) = mean(temp);
    nuclear_area(i,2) = std(ncArea)./nuclear_area(i,1);
end

fprintf(['Mean nuclear area: ' num2str(nuclear_area(1,1)) 'um^2\n'])
fprintf(['Nuclear area asymmetry: ' num2str(nuclear_area(1,2)) '\n'])

%% nuclear 3D spatial arrangement 

CoM = vertcat(nuc.CoM); 
emCoM = vertcat(params.emCoM); 

% Embryo-level
nc_idx = [0 cumsum(ncNumber')]+1;
nuclear_dist = zeros(size(ncNumber,2),1);

for i = 1: length(ncNumber) % # of nucleus inside a single embryo
    temp = CoM(nc_idx(i):nc_idx(i+1)-1,:);
    ncDist = 1: size(temp,1);
    for ii = 1: size(temp,1) % each nucleus 
        ncDist(ii) = sqrt( (temp(ii,1)-emCoM(i,1))^2+(temp(ii,2)-emCoM(i,2))^2+(temp(ii,3)-emCoM(i,3))^2 ).*res_x ; 
    end
    nuclear_dist(i,1) = mean(ncDist); % mean 3D spatial displacement 
end

fprintf(['Mean nuclear displacement: ' num2str(nuclear_dist(1,1)) 'um\n'])

%% nearest distance between nuclei

% preprocess 
    nc_idx = [0 cumsum(ncNumber')] + 1;
    ncDist = [];
        for i = 1: length(ncNumber') % # of nucleus inside a single embryo
            temp = CoM(em_idx(i):em_idx(i+1)-1,:);
            for ii = 1: size(temp,1) % each nucleus 
                pos = [(CoM(ii,1)-emCoM(i,1)) (CoM(ii,2)-emCoM(i,2)) (CoM(ii,3)-emCoM(i,3))] .*res_x;% / emRadi_a(i);
                ncDist = [ncDist; pos];
            end
        end

nearest = zeros(size(ncNumber,2),1);
for i = 1:length(ncNumber)  
    % get pos
    ncCoM = CoM(nc_idx(i):nc_idx(i+1)-1, :);  
    
    % calculate distance matrxi
    dist_matrix = squareform(pdist(ncCoM)); 
    dist_matrix(logical(eye(size(dist_matrix)))) = Inf;
    
    % nearest_distances
    nearest_distances = min(dist_matrix, [], 2) .* res_x;
    
    % mean of nearest distances
    nearest(i, 1) = mean(nearest_distances); %nearest distance between nuclei [um]
end

fprintf(['Nearest distance between nuclei: ' num2str(nearest) 'um\n'])

