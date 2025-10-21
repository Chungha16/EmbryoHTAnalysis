function center_of_mass = CenterOfMass(matrix)
    [rows, cols, pages] = size(matrix);
    
    matrix = double(matrix);
    totalMass = sum(matrix(:));
    centerX = 0;
    centerY = 0;
    centerZ = 0;

    for x = 1:rows
        for y = 1:cols
            for z = 1:pages
                mass = matrix(x, y, z);
                centerX = centerX + (x * mass);
                centerY = centerY + (y * mass);
                centerZ = centerZ + (z * mass);
            end
        end
    end

    centerX = centerX / totalMass;
    centerY = centerY / totalMass;
    centerZ = centerZ / totalMass;

    center_of_mass = [centerX, centerY, centerZ];
end
