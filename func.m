sz = 10;
for i=1:sz
   syms (['x',num2str(i)]);
end
inputDirs = ['/path/to/Workspace/proveUnsat/parser_python/readable_back/'];
output = [inputDirs,'Record'];
files = dir(inputDirs);
fid_output = fopen(output,'w'); %clear the file
fclose(fid_output);

for i = 1 : length(files)
    count = 1;
    if(files(i).isdir == 0) && ~strcmp(files(i).name,'Record')
        'process file: '+ int2str(i) 
        fid_output = fopen(output,'a');
        name = [inputDirs,files(i).name]
        fid = fopen(name,'r');   
        markConvex = str2num(fgetl(fid)); %#ok<ST2NM>
        constraints = sym(zeros(length(markConvex),1));
        count = 1;
        while 1
            line = fgetl(fid);
            if line == -1
                break
            end
            constraints(count) = line;
            count = count + 1;
        end
        [res,isReturnRange,lb,ub,x0] = classification(constraints,markConvex);
        fprintf(fid_output,'%s\n',name);
        fprintf(fid_output,'%s\n',res);
        fprintf(fid_output,'%d\n',isReturnRange);
        fclose(fid_output);
        dlmwrite(output,lb,'delimiter',' ','-append');
        dlmwrite(output,ub,'delimiter',' ','-append');
        dlmwrite(output,x0,'delimiter',' ','-append');
    end    
end